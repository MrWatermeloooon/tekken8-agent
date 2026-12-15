#include "t8_v2/ppo.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace t8::v2 {
namespace {

constexpr int kThreads = 256;
// policy loss, value loss, entropy, KL, clip fraction, gradient norm,
// decision samples, decision entropy.
constexpr std::size_t kMetricCount = 8;

void validate_actor_config(const ActorCriticConfig& config) {
    if (config.observation_size <= 0 || config.action_count <= 1 || config.hidden_size <= 0 ||
        config.action_count == std::numeric_limits<int>::max()) {
        throw std::invalid_argument("actor-critic dimensions must be positive and representable");
    }
    if (config.shared_layers < 1 || config.shared_layers > 8 || config.head_layers < 0 || config.head_layers > 6) {
        throw std::invalid_argument("actor-critic depth must be 1-8 shared layers and 0-6 head layers");
    }
    if (config.action_feature_size < 0 || config.universal_action_count < 0 ||
        config.universal_action_count > config.action_count || config.catalog_sha256.size() != 64 ||
        config.roster_version.empty() || config.roster_version.size() >= 24 ||
        config.observation_contract.empty() || config.observation_contract.size() >= 32 ||
        config.action_contract.empty() || config.action_contract.size() >= 32) {
        throw std::invalid_argument("actor-critic policy contract metadata is invalid");
    }
    if (!std::isfinite(config.observation_clip) || config.observation_clip <= 0.0F ||
        !std::isfinite(config.observation_epsilon) || config.observation_epsilon <= 0.0F) {
        throw std::invalid_argument("observation normalizer clip/epsilon must be finite and positive");
    }
}

std::size_t checked_product(std::size_t left, std::size_t right, const char* description) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::invalid_argument(std::string(description) + " overflows size_t");
    }
    return left * right;
}

std::size_t checked_rollout_samples(std::size_t environments, std::size_t horizon) {
    if (environments == 0 || horizon == 0) {
        throw std::invalid_argument("rollout dimensions must be greater than zero");
    }
    return checked_product(environments, horizon, "rollout sample count");
}

void validate_allocation(
    std::size_t rows,
    std::size_t columns,
    std::size_t element_size,
    const char* description) {
    const auto elements = checked_product(rows, columns, description);
    static_cast<void>(checked_product(elements, element_size, description));
}

void validate_ppo_coefficients(const PpoUpdateConfig& config) {
    const bool finite = std::isfinite(config.learning_rate) && std::isfinite(config.clip_range) &&
        std::isfinite(config.value_clip_range) && std::isfinite(config.target_kl) &&
        std::isfinite(config.value_coefficient) && std::isfinite(config.entropy_coefficient) &&
        std::isfinite(config.max_gradient_norm) && std::isfinite(config.adam_beta1) &&
        std::isfinite(config.adam_beta2) && std::isfinite(config.adam_epsilon);
    if (!finite || config.learning_rate <= 0.0F || config.clip_range < 0.0F ||
        config.value_clip_range < 0.0F || config.target_kl < 0.0F ||
        config.value_coefficient < 0.0F || config.entropy_coefficient < 0.0F ||
        config.max_gradient_norm <= 0.0F || config.adam_beta1 < 0.0F ||
        config.adam_beta1 >= 1.0F || config.adam_beta2 < 0.0F ||
        config.adam_beta2 >= 1.0F || config.adam_epsilon <= 0.0F) {
        throw std::invalid_argument("PPO optimizer coefficients are invalid or non-finite");
    }
}

void check_cuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

void check_cublas(cublasStatus_t result, const char* operation) {
    if (result != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed with cuBLAS status " +
                                 std::to_string(static_cast<int>(result)));
    }
}

cudaStream_t as_stream(void* stream) {
    return reinterpret_cast<cudaStream_t>(stream);
}

int blocks_for(std::size_t count) {
    const std::size_t blocks = count / kThreads + (count % kThreads != 0 ? 1 : 0);
    if (blocks == 0 || blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("CUDA launch grid is empty or exceeds the supported range");
    }
    return static_cast<int>(blocks);
}

__global__ void bias_tanh_kernel(
    float* values,
    const float* bias,
    std::size_t element_count,
    int width) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= element_count) return;
    values[index] = tanhf(values[index] + bias[index % width]);
}

__global__ void bias_kernel(
    float* values,
    const float* bias,
    std::size_t element_count,
    int width) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= element_count) return;
    values[index] += bias[index % width];
}

__global__ void normalize_observations_kernel(
    const float* input,
    const float* mean,
    const float* inverse_standard_deviation,
    float* output,
    std::size_t element_count,
    int width,
    float clip) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= element_count) return;
    const int feature = static_cast<int>(index % width);
    const float value = (input[index] - mean[feature]) * inverse_standard_deviation[feature];
    output[index] = fminf(clip, fmaxf(-clip, value));
}

// One block per feature. Two passes (mean, then centered squares) in double
// keep the variance stable for large rollouts; fixed-order shared-memory
// reductions keep it deterministic for exact resume.
__global__ void observation_moments_kernel(
    const float* observations,
    std::size_t sample_count,
    int width,
    double* batch_mean,
    double* batch_m2) {
    __shared__ double shared[kThreads];
    const int feature = blockIdx.x;
    if (feature >= width) return;
    double local = 0.0;
    for (std::size_t sample = threadIdx.x; sample < sample_count; sample += blockDim.x) {
        local += static_cast<double>(observations[sample * width + feature]);
    }
    shared[threadIdx.x] = local;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const double mean = shared[0] / static_cast<double>(sample_count);
    __syncthreads();
    local = 0.0;
    for (std::size_t sample = threadIdx.x; sample < sample_count; sample += blockDim.x) {
        const double centered = static_cast<double>(observations[sample * width + feature]) - mean;
        local += centered * centered;
    }
    shared[threadIdx.x] = local;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        batch_mean[feature] = mean;
        batch_m2[feature] = shared[0];
    }
}

// Chan et al. parallel merge of the rollout's moments into the running ones.
__global__ void merge_observation_moments_kernel(
    const double* batch_mean,
    const double* batch_m2,
    double running_count,
    double batch_count,
    float* mean,
    float* variance,
    int width) {
    const int feature = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature >= width) return;
    const double total = running_count + batch_count;
    const double delta = batch_mean[feature] - static_cast<double>(mean[feature]);
    const double m2 = static_cast<double>(variance[feature]) * running_count + batch_m2[feature] +
        delta * delta * running_count * batch_count / total;
    mean[feature] = static_cast<float>(static_cast<double>(mean[feature]) + delta * batch_count / total);
    variance[feature] = static_cast<float>(m2 / total);
}

__global__ void refresh_inverse_standard_deviation_kernel(
    const float* variance,
    float* inverse_standard_deviation,
    int width,
    float epsilon) {
    const int feature = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature >= width) return;
    inverse_standard_deviation[feature] = 1.0F / sqrtf(variance[feature] + epsilon);
}

__device__ __forceinline__ std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

__device__ __forceinline__ float uniform01(
    std::uint64_t seed,
    std::uint64_t step,
    std::size_t lane) {
    const std::uint64_t bits = splitmix64(seed ^ splitmix64(step) ^ splitmix64(lane));
    return static_cast<float>((bits >> 40U) + 0.5) * (1.0F / 16777216.0F);
}

__global__ void masked_sample_kernel(
    const float* actor_critic_output,
    const std::uint8_t* action_masks,
    std::size_t environment_count,
    int action_count,
    std::uint64_t seed,
    std::uint64_t step,
    bool deterministic,
    float* logits,
    std::int64_t* actions,
    float* log_probabilities,
    float* values,
    float* entropies) {
    const std::size_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= environment_count) return;
    const int output_width = action_count + 1;
    const std::size_t output_base = lane * output_width;
    const std::size_t action_base = lane * action_count;

    float maximum = -3.402823466e38F;
    int best_action = 0;
    bool any_legal = false;
    for (int action = 0; action < action_count; ++action) {
        const float logit = actor_critic_output[output_base + action];
        logits[action_base + action] = logit;
        if (action_masks[action_base + action]) {
            if (!any_legal || logit > maximum) {
                maximum = logit;
                best_action = action;
            }
            any_legal = true;
        }
    }
    if (!any_legal) {
        maximum = actor_critic_output[output_base];
        best_action = 0;
    }

    float sum = 0.0F;
    for (int action = 0; action < action_count; ++action) {
        if ((any_legal && action_masks[action_base + action]) || (!any_legal && action == 0)) {
            sum += expf(actor_critic_output[output_base + action] - maximum);
        }
    }
    sum = fmaxf(sum, 1e-20F);

    int selected = best_action;
    if (!deterministic) {
        const float target = uniform01(seed, step, lane) * sum;
        float cumulative = 0.0F;
        for (int action = 0; action < action_count; ++action) {
            if ((any_legal && action_masks[action_base + action]) || (!any_legal && action == 0)) {
                cumulative += expf(actor_critic_output[output_base + action] - maximum);
                if (target <= cumulative) {
                    selected = action;
                    break;
                }
            }
        }
    }

    const float log_sum = logf(sum) + maximum;
    float entropy = 0.0F;
    for (int action = 0; action < action_count; ++action) {
        if ((any_legal && action_masks[action_base + action]) || (!any_legal && action == 0)) {
            const float log_probability = actor_critic_output[output_base + action] - log_sum;
            const float probability = expf(log_probability);
            entropy -= probability * log_probability;
        }
    }
    actions[lane] = selected;
    log_probabilities[lane] = actor_critic_output[output_base + selected] - log_sum;
    values[lane] = actor_critic_output[output_base + action_count];
    entropies[lane] = entropy;
}

// Start of a sample's candidate table; -1 when its table index is out of range.
__device__ long long feature_table_offset(const std::int32_t* tables, int table_count, std::size_t lane,
                                          int action_count, int feature_size) {
    const int table = tables == nullptr ? 0 : tables[lane];
    if (table < 0 || table >= table_count) return -1;
    return static_cast<long long>(table) * action_count * feature_size;
}

__global__ void parametric_policy_output_kernel(
    const float* query_and_value,
    const float* action_features_t,  // [table, feature, action] for coalesced reads across actions
    const std::int32_t* tables,
    int table_count,
    std::size_t batch_size,
    int action_count,
    int feature_size,
    float* policy_output) {
    extern __shared__ float shared_query[];
    const std::size_t lane = blockIdx.x;
    if (lane >= batch_size) return;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t query_base = lane * static_cast<std::size_t>(feature_size + 1);
    const std::size_t output_base = lane * static_cast<std::size_t>(action_count + 1);
    for (int f = tid; f <= feature_size; f += static_cast<int>(blockDim.x)) {
        shared_query[f] = query_and_value[query_base + f];
    }
    __syncthreads();
    const long long table_base = feature_table_offset(tables, table_count, lane, action_count, feature_size);
    if (table_base < 0) {
        // An invalid table makes the sample non-finite, which the sampler and the
        // rollout validation reject, instead of silently scoring another character.
        for (int action = tid; action <= action_count; action += static_cast<int>(blockDim.x)) {
            policy_output[output_base + action] = nanf("");
        }
        return;
    }
    const float scale = rsqrtf(static_cast<float>(feature_size));
    const float* table_t = action_features_t + static_cast<std::size_t>(table_base);
    for (int action = tid; action < action_count; action += static_cast<int>(blockDim.x)) {
        float score = 0.0F;
        for (int feature = 0; feature < feature_size; ++feature) {
            score += shared_query[feature] * table_t[static_cast<std::size_t>(feature) * action_count + action];
        }
        policy_output[output_base + action] = score * scale;
    }
    if (tid == 0) {
        policy_output[output_base + action_count] = shared_query[feature_size];
    }
}

__global__ void parametric_policy_gradient_kernel(
    const float* policy_gradients,
    const float* action_features,
    const std::int32_t* tables,
    int table_count,
    std::size_t batch_size,
    int action_count,
    int feature_size,
    float* query_gradients) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t query_width = static_cast<std::size_t>(feature_size + 1);
    if (index >= batch_size * query_width) return;
    const std::size_t lane = index / query_width;
    const int feature = static_cast<int>(index % query_width);
    const std::size_t policy_base = lane * static_cast<std::size_t>(action_count + 1);
    if (feature == feature_size) {
        query_gradients[index] = policy_gradients[policy_base + action_count];
        return;
    }
    const float scale = rsqrtf(static_cast<float>(feature_size));
    const long long table_base = feature_table_offset(tables, table_count, lane, action_count, feature_size);
    if (table_base < 0) {
        query_gradients[index] = nanf("");
        return;
    }
    float gradient = 0.0F;
    for (int action = 0; action < action_count; ++action) {
        gradient += policy_gradients[policy_base + action] *
            action_features[static_cast<std::size_t>(table_base) + static_cast<std::size_t>(action) * feature_size + feature];
    }
    query_gradients[index] = gradient * scale;
}

__global__ void gather_minibatch_kernel(
    const float* source_observations,
    const std::uint8_t* source_masks,
    const std::int64_t* source_actions,
    const float* source_old_log_probabilities,
    const float* source_old_values,
    const float* source_advantages,
    const float* source_returns,
    const std::int32_t* source_tables,
    const std::size_t* permutation,
    std::size_t batch_offset,
    std::size_t batch_size,
    int observation_size,
    int action_count,
    float* observations,
    std::uint8_t* masks,
    std::int64_t* actions,
    float* old_log_probabilities,
    float* old_values,
    float* advantages,
    float* returns,
    std::int32_t* tables) {
    const std::size_t lane = blockIdx.x;
    if (lane >= batch_size) return;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t source = permutation[batch_offset + lane];
    const float* src_obs = source_observations + source * static_cast<std::size_t>(observation_size);
    float* dst_obs = observations + lane * static_cast<std::size_t>(observation_size);
    for (int feature = tid; feature < observation_size; feature += static_cast<int>(blockDim.x)) {
        dst_obs[feature] = src_obs[feature];
    }
    const std::uint8_t* src_mask = source_masks + source * static_cast<std::size_t>(action_count);
    std::uint8_t* dst_mask = masks + lane * static_cast<std::size_t>(action_count);
    for (int action = tid; action < action_count; action += static_cast<int>(blockDim.x)) {
        dst_mask[action] = src_mask[action];
    }
    if (tid == 0) {
        tables[lane] = source_tables == nullptr ? 0 : source_tables[source];
        actions[lane] = source_actions[source];
        old_log_probabilities[lane] = source_old_log_probabilities[source];
        old_values[lane] = source_old_values[source];
        advantages[lane] = source_advantages[source];
        returns[lane] = source_returns[source];
    }
}

__global__ void validate_rollout_kernel(
    const float* observations,
    const std::uint8_t* masks,
    const std::int64_t* actions,
    const float* old_log_probabilities,
    const float* old_values,
    const float* advantages,
    const float* returns,
    std::size_t sample_count,
    int observation_size,
    int action_count,
    int* invalid) {
    const std::size_t sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= sample_count) return;
    bool finite = isfinite(old_log_probabilities[sample]) && isfinite(old_values[sample]) &&
        isfinite(advantages[sample]) && isfinite(returns[sample]);
    for (int feature = 0; feature < observation_size && finite; ++feature) {
        finite = isfinite(observations[sample * observation_size + feature]);
    }
    bool any_legal = false;
    for (int action = 0; action < action_count; ++action) {
        any_legal = any_legal || masks[sample * action_count + action] != 0;
    }
    const std::int64_t selected = actions[sample];
    const bool valid_action = selected >= 0 && selected < action_count &&
        ((any_legal && masks[sample * action_count + selected] != 0) ||
         (!any_legal && selected == 0));
    if (!finite || !valid_action) atomicExch(invalid, 1);
}

__global__ void ppo_output_gradient_kernel(
    const float* actor_critic_output,
    const std::uint8_t* masks,
    const std::int64_t* actions,
    const float* old_log_probabilities,
    const float* old_values,
    const float* advantages,
    const float* returns,
    std::size_t batch_size,
    int action_count,
    float clip_range,
    float value_clip_range,
    float value_coefficient,
    float entropy_coefficient,
    float* output_gradients,
    float* metric_sums,
    float* sample_entropy = nullptr,           // [rollout sample] entropy, first epoch only
    std::uint8_t* sample_decision = nullptr,   // [rollout sample] 1 if more than one action was legal
    const std::size_t* permutation = nullptr,  // minibatch lane -> rollout sample
    std::size_t batch_offset = 0) {
    const std::size_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= batch_size) return;
    const int width = action_count + 1;
    const std::size_t base = lane * width;
    const std::size_t mask_base = lane * action_count;
    bool any_legal = false;
    float maximum = -3.402823466e38F;
    for (int action = 0; action < action_count; ++action) {
        if (masks[mask_base + action]) {
            any_legal = true;
            maximum = fmaxf(maximum, actor_critic_output[base + action]);
        }
    }
    if (!any_legal) maximum = actor_critic_output[base];
    float probability_sum = 0.0F;
    for (int action = 0; action < action_count; ++action) {
        if ((any_legal && masks[mask_base + action]) || (!any_legal && action == 0)) {
            probability_sum += expf(actor_critic_output[base + action] - maximum);
        }
    }
    probability_sum = fmaxf(probability_sum, 1e-20F);
    const float log_sum = logf(probability_sum) + maximum;
    const int recorded = static_cast<int>(actions[lane]);
    const int selected = any_legal ? recorded : 0;
    const float new_log_probability = actor_critic_output[base + selected] - log_sum;
    const float log_ratio = new_log_probability - old_log_probabilities[lane];
    const float ratio = expf(log_ratio);
    const float advantage = advantages[lane];
    const float unclipped = ratio * advantage;
    const float clipped_ratio = fminf(1.0F + clip_range, fmaxf(1.0F - clip_range, ratio));
    const float clipped = clipped_ratio * advantage;
    const bool use_unclipped = unclipped <= clipped;
    const float policy_loss = -fminf(unclipped, clipped);
    const float log_probability_gradient = use_unclipped ? -advantage * ratio : 0.0F;

    float entropy = 0.0F;
    int legal_count = 0;
    for (int action = 0; action < action_count; ++action) {
        const bool legal = (any_legal && masks[mask_base + action]) || (!any_legal && action == 0);
        if (!legal) {
            output_gradients[base + action] = 0.0F;
            continue;
        }
        ++legal_count;
        const float log_probability = actor_critic_output[base + action] - log_sum;
        const float probability = expf(log_probability);
        entropy -= probability * log_probability;
        const float selected_delta = action == selected ? 1.0F : 0.0F;
        output_gradients[base + action] =
            (log_probability_gradient * (selected_delta - probability)) /
            static_cast<float>(batch_size);
    }
    for (int action = 0; action < action_count; ++action) {
        if ((any_legal && masks[mask_base + action]) || (!any_legal && action == 0)) {
            const float log_probability = actor_critic_output[base + action] - log_sum;
            const float probability = expf(log_probability);
            output_gradients[base + action] += entropy_coefficient * probability *
                (log_probability + entropy) / static_cast<float>(batch_size);
        }
    }
    const float value = actor_critic_output[base + action_count];
    const float value_error = value - returns[lane];
    float value_gradient = value_error;
    float value_loss = 0.5F * value_error * value_error;
    if (value_clip_range > 0.0F) {
        const float value_delta = value - old_values[lane];
        const float clipped_value = old_values[lane] +
            fminf(value_clip_range, fmaxf(-value_clip_range, value_delta));
        const float clipped_error = clipped_value - returns[lane];
        const float clipped_loss = 0.5F * clipped_error * clipped_error;
        if (clipped_loss > value_loss) {
            value_loss = clipped_loss;
            value_gradient = fabsf(value_delta) <= value_clip_range ? clipped_error : 0.0F;
        }
    }
    output_gradients[base + action_count] =
        value_coefficient * value_gradient / static_cast<float>(batch_size);

    atomicAdd(metric_sums + 0, policy_loss);
    atomicAdd(metric_sums + 1, value_loss);
    atomicAdd(metric_sums + 2, entropy);
    atomicAdd(metric_sums + 3, (ratio - 1.0F) - log_ratio);
    atomicAdd(metric_sums + 4, fabsf(ratio - 1.0F) > clip_range ? 1.0F : 0.0F);
    if (legal_count > 1) {
        atomicAdd(metric_sums + 6, 1.0F);
        atomicAdd(metric_sums + 7, entropy);
    }
    if (sample_entropy != nullptr) {
        const std::size_t sample = permutation[batch_offset + lane];
        sample_entropy[sample] = entropy;
        sample_decision[sample] = legal_count > 1 ? 1 : 0;
    }
}

// Sums the per-sample entropy of decision samples in a fixed order (one block,
// strided per thread, then a fixed tree), so the result is bit-reproducible;
// atomicAdd order is not, and this value feeds back into training (the entropy target).
__global__ void deterministic_decision_entropy_kernel(
    const float* sample_entropy,
    const std::uint8_t* sample_decision,
    std::size_t count,
    float* result) {  // [entropy sum, decision count]
    __shared__ double entropy_sums[kThreads];
    __shared__ double decision_counts[kThreads];
    double entropy_sum = 0.0;
    double decisions = 0.0;
    for (std::size_t index = threadIdx.x; index < count; index += blockDim.x) {
        if (sample_decision[index]) {
            entropy_sum += sample_entropy[index];
            decisions += 1.0;
        }
    }
    entropy_sums[threadIdx.x] = entropy_sum;
    decision_counts[threadIdx.x] = decisions;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            entropy_sums[threadIdx.x] += entropy_sums[threadIdx.x + stride];
            decision_counts[threadIdx.x] += decision_counts[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        result[0] = static_cast<float>(entropy_sums[0]);
        result[1] = static_cast<float>(decision_counts[0]);
    }
}

// A sample is a choice decision when more than one action is legal.
__global__ void decision_flags_kernel(const std::uint8_t* masks, int action_count, std::size_t count,
                                      std::uint8_t* decision) {
    const std::size_t sample = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (sample >= count) return;
    const std::uint8_t* mask = masks + sample * static_cast<std::size_t>(action_count);
    int legal = 0;
    for (int action = 0; action < action_count && legal < 2; ++action) legal += mask[action] != 0;
    decision[sample] = legal > 1 ? 1 : 0;
}

template <typename T>
struct ScopedDeviceBuffer {
    T* pointer = nullptr;
    explicit ScopedDeviceBuffer(std::size_t count) {
        check_cuda(cudaMalloc(&pointer, sizeof(T) * count), "allocate PPO diagnostic buffer");
    }
    ~ScopedDeviceBuffer() { cudaFree(pointer); }
    ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
};

__global__ void tanh_backward_kernel(
    const float* upstream,
    const float* activation,
    float* gradient,
    std::size_t count) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    gradient[index] = upstream[index] * (1.0F - activation[index] * activation[index]);
}

constexpr int kGradNormBlocks = 64;

// Stage 1: 64 blocks reduce every gradient tensor in parallel into fixed per-block partials.
__global__ void gradient_square_sum_stage1_kernel(
    const float* const* tensors,
    const std::size_t* counts,
    int tensor_count,
    float* partial_sums) {
    __shared__ float shared[kThreads];
    const std::size_t global_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t global_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    float local = 0.0F;
    for (int tensor = 0; tensor < tensor_count; ++tensor) {
        const float* values = tensors[tensor];
        const std::size_t count = counts[tensor];
        for (std::size_t index = global_tid; index < count; index += global_stride) {
            const float v = values[index];
            local += v * v;
        }
    }
    shared[threadIdx.x] = local;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial_sums[blockIdx.x] = shared[0];
}

// Stage 2: deterministic fixed-order reduction of the 64 block partials.
__global__ void gradient_square_sum_stage2_kernel(
    const float* partial_sums,
    float* sum,
    float* metrics) {
    __shared__ float shared[kGradNormBlocks];
    const int tid = static_cast<int>(threadIdx.x);
    shared[tid] = partial_sums[tid];
    __syncthreads();
    for (int stride = kGradNormBlocks / 2; stride > 0; stride /= 2) {
        if (tid < stride) shared[tid] += shared[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        sum[0] = shared[0];
        atomicAdd(metrics + 5, sqrtf(shared[0]));
    }
}

// Separate heads: the policy head's [batch, outputs - 1] and the value head's [batch, 1]
// into the shared [batch, outputs] layout, and gradients back out of it.
__global__ void pack_heads_kernel(const float* policy, const float* value, float* output, std::size_t batch,
                                  int outputs) {
    const std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (index >= batch * static_cast<std::size_t>(outputs)) return;
    const std::size_t sample = index / static_cast<std::size_t>(outputs);
    const int column = static_cast<int>(index % static_cast<std::size_t>(outputs));
    output[index] = column + 1 < outputs ? policy[sample * static_cast<std::size_t>(outputs - 1) + column] : value[sample];
}

__global__ void unpack_heads_kernel(const float* gradient, float* policy, float* value, std::size_t batch,
                                    int outputs) {
    const std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (index >= batch * static_cast<std::size_t>(outputs)) return;
    const std::size_t sample = index / static_cast<std::size_t>(outputs);
    const int column = static_cast<int>(index % static_cast<std::size_t>(outputs));
    if (column + 1 < outputs) policy[sample * static_cast<std::size_t>(outputs - 1) + column] = gradient[index];
    else value[sample] = gradient[index];
}

__global__ void add_in_place_kernel(float* target, const float* addend, std::size_t count) {
    const std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (index < count) target[index] += addend[index];
}

__global__ void adam_kernel(
    float* parameters,
    const float* gradients,
    float* first_moment,
    float* second_moment,
    std::size_t count,
    const float* gradient_square_sum,
    float max_gradient_norm,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float bias_correction1,
    float bias_correction2) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float norm = sqrtf(gradient_square_sum[0]);
    if (!isfinite(norm)) return;
    const float scale = norm > max_gradient_norm ? max_gradient_norm / fmaxf(norm, 1e-12F) : 1.0F;
    const float gradient = gradients[index] * scale;
    const float m = beta1 * first_moment[index] + (1.0F - beta1) * gradient;
    const float v = beta2 * second_moment[index] + (1.0F - beta2) * gradient * gradient;
    first_moment[index] = m;
    second_moment[index] = v;
    parameters[index] -= learning_rate * (m / bias_correction1) /
        (sqrtf(v / bias_correction2) + epsilon);
}

template <typename T>
std::vector<T> download(
    const T* source,
    std::size_t count,
    cudaStream_t stream,
    const char* operation) {
    std::vector<T> result(count);
    check_cuda(cudaMemcpyAsync(result.data(), source, sizeof(T) * count,
                               cudaMemcpyDeviceToHost, stream), operation);
    check_cuda(cudaStreamSynchronize(stream), "synchronize policy download");
    return result;
}

}  // namespace

std::vector<float> debug_ppo_objective_gradient(
    std::span<const float> logits_and_value,
    std::span<const std::uint8_t> action_mask,
    std::int64_t action,
    float old_log_probability,
    float old_value,
    float advantage,
    float return_value,
    const PpoUpdateConfig& config) {
    validate_ppo_coefficients(config);
    const bool any_legal = std::any_of(
        action_mask.begin(), action_mask.end(), [](std::uint8_t value) { return value != 0; });
    const bool valid_selected_action = action >= 0 &&
        static_cast<std::size_t>(action) < action_mask.size() &&
        ((any_legal && action_mask[static_cast<std::size_t>(action)] != 0) ||
         (!any_legal && action == 0));
    if (logits_and_value.size() < 3 || action_mask.size() + 1 != logits_and_value.size() ||
        !valid_selected_action ||
        !std::all_of(logits_and_value.begin(), logits_and_value.end(),
                     [](float value) { return std::isfinite(value); }) ||
        !std::isfinite(old_log_probability) || !std::isfinite(old_value) ||
        !std::isfinite(advantage) || !std::isfinite(return_value)) {
        throw std::invalid_argument("invalid PPO diagnostic objective input");
    }
    const int action_count = static_cast<int>(action_mask.size());
    ScopedDeviceBuffer<float> device_output(logits_and_value.size());
    ScopedDeviceBuffer<std::uint8_t> device_mask(action_mask.size());
    ScopedDeviceBuffer<std::int64_t> device_action(1);
    ScopedDeviceBuffer<float> device_old_log_probability(1);
    ScopedDeviceBuffer<float> device_old_value(1);
    ScopedDeviceBuffer<float> device_advantage(1);
    ScopedDeviceBuffer<float> device_return(1);
    ScopedDeviceBuffer<float> device_gradient(logits_and_value.size());
    ScopedDeviceBuffer<float> device_metrics(kMetricCount);
    check_cuda(cudaMemcpy(device_output.pointer, logits_and_value.data(),
                          sizeof(float) * logits_and_value.size(), cudaMemcpyHostToDevice),
               "upload PPO diagnostic output");
    check_cuda(cudaMemcpy(device_mask.pointer, action_mask.data(),
                          sizeof(std::uint8_t) * action_mask.size(), cudaMemcpyHostToDevice),
               "upload PPO diagnostic mask");
    check_cuda(cudaMemcpy(device_action.pointer, &action, sizeof(action), cudaMemcpyHostToDevice),
               "upload PPO diagnostic action");
    check_cuda(cudaMemcpy(device_old_log_probability.pointer, &old_log_probability, sizeof(float),
                          cudaMemcpyHostToDevice), "upload PPO diagnostic old log probability");
    check_cuda(cudaMemcpy(device_old_value.pointer, &old_value, sizeof(float), cudaMemcpyHostToDevice),
               "upload PPO diagnostic old value");
    check_cuda(cudaMemcpy(device_advantage.pointer, &advantage, sizeof(float), cudaMemcpyHostToDevice),
               "upload PPO diagnostic advantage");
    check_cuda(cudaMemcpy(device_return.pointer, &return_value, sizeof(float), cudaMemcpyHostToDevice),
               "upload PPO diagnostic return");
    check_cuda(cudaMemset(device_metrics.pointer, 0, sizeof(float) * kMetricCount),
               "clear PPO diagnostic metrics");
    ppo_output_gradient_kernel<<<1, 1>>>(
        device_output.pointer, device_mask.pointer, device_action.pointer,
        device_old_log_probability.pointer, device_old_value.pointer,
        device_advantage.pointer, device_return.pointer, 1, action_count,
        config.clip_range, config.value_clip_range, config.value_coefficient,
        config.entropy_coefficient, device_gradient.pointer, device_metrics.pointer);
    check_cuda(cudaGetLastError(), "launch PPO diagnostic objective gradient");
    std::vector<float> gradient(logits_and_value.size());
    check_cuda(cudaMemcpy(gradient.data(), device_gradient.pointer,
                          sizeof(float) * gradient.size(), cudaMemcpyDeviceToHost),
               "download PPO diagnostic gradient");
    return gradient;
}

struct GpuActorCritic::Impl {
    std::size_t capacity;
    ActorCriticConfig config;
    cublasHandle_t cublas = nullptr;
    cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;

    // One dense layer: parameters, Adam state, and per-sample activations and gradients.
    struct Dense {
        int in = 0;
        int out = 0;
        float* w = nullptr;
        float* b = nullptr;
        float* gw = nullptr;
        float* gb = nullptr;
        float* m1w = nullptr;
        float* m1b = nullptr;
        float* m2w = nullptr;
        float* m2b = nullptr;
        float* act = nullptr;       // [capacity, out] outputs (tanh applied for hidden layers)
        float* upstream = nullptr;  // [capacity, out] gradient with respect to act
        float* grad = nullptr;      // [capacity, out] gradient with respect to the pre-activation
        [[nodiscard]] std::size_t weights() const noexcept { return static_cast<std::size_t>(in) * out; }
    };
    // Shared tanh layers; with head_layers > 0 the policy (or parametric query) and the
    // value each add head_layers tanh layers and an output layer of their own. The
    // canonical tensor order (checkpoints, Adam, gradient norm) is trunk, policy head,
    // value head, outputs: the original network's w1, b1, w2, b2, w_out, b_out.
    std::vector<Dense> trunk;
    std::vector<Dense> policy_head;
    std::vector<Dense> value_head;
    std::vector<Dense> outputs;           // [shared output] or [policy output, value output]
    float* value_trunk_gradient = nullptr;  // separate heads: the value head's gradient into the trunk
    const float** device_gradient_list = nullptr;
    std::size_t* device_gradient_counts = nullptr;
    int gradient_tensor_count = 0;

    [[nodiscard]] bool separate_heads() const noexcept { return config.head_layers > 0; }
    [[nodiscard]] std::vector<Dense*> all_layers() {
        std::vector<Dense*> layers;
        for (auto* group : {&trunk, &policy_head, &value_head, &outputs}) {
            for (auto& layer : *group) layers.push_back(&layer);
        }
        return layers;
    }

    float* actor_critic_output = nullptr;
    float* parametric_policy_output = nullptr;
    float* parametric_policy_gradients = nullptr;
    float* action_features = nullptr;
    float* action_features_t = nullptr;  // transposed [table, feature, action]
    float* ones_vector = nullptr;        // [capacity] all 1.0F for coalesced cublasSgemv bias gradients
    float* gradient_partial_sums = nullptr;
    bool action_features_initialized = false;
    int feature_tables = 1;
    std::int32_t* train_tables = nullptr;
    float* logits = nullptr;
    std::int64_t* actions = nullptr;
    float* log_probabilities = nullptr;
    float* values = nullptr;
    float* entropies = nullptr;

    float* train_observations = nullptr;
    std::uint8_t* train_masks = nullptr;
    std::int64_t* train_actions = nullptr;
    float* train_old_log_probabilities = nullptr;
    float* train_old_values = nullptr;
    float* train_advantages = nullptr;
    float* train_returns = nullptr;
    float* output_gradients = nullptr;

    float* gradient_square_sum = nullptr;
    float* metric_sums = nullptr;
    int* invalid_rollout = nullptr;
    std::uint64_t optimizer_step = 0;

    float* observation_mean = nullptr;
    float* observation_variance = nullptr;
    float* observation_inverse_standard_deviation = nullptr;
    double* observation_batch_mean = nullptr;
    double* observation_batch_m2 = nullptr;
    float* normalized_observations = nullptr;
    std::uint64_t observation_count = 0;

    [[nodiscard]] bool normalizing() const noexcept {
        return config.observation_normalization && observation_count > 0;
    }

    [[nodiscard]] bool parametric() const noexcept { return config.action_feature_size > 0; }
    [[nodiscard]] int network_output_size() const noexcept {
        return (parametric() ? config.action_feature_size : config.action_count) + 1;
    }

    Impl(std::size_t requested_capacity, ActorCriticConfig network_config, std::uint64_t seed)
        : capacity(requested_capacity), config(network_config) {
        if (capacity == 0 || capacity > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("policy capacity must be positive and fit cuBLAS dimensions");
        }
        validate_actor_config(config);
        const auto observations = static_cast<std::size_t>(config.observation_size);
        const auto actions_count = static_cast<std::size_t>(config.action_count);
        const auto hidden_count = static_cast<std::size_t>(config.hidden_size);
        const auto output_count = static_cast<std::size_t>(network_output_size());
        validate_allocation(hidden_count, observations, sizeof(float), "layer-1 weights");
        validate_allocation(hidden_count, hidden_count, sizeof(float), "hidden weights");
        validate_allocation(output_count, hidden_count, sizeof(float), "output weights");
        validate_allocation(capacity, observations, sizeof(float), "policy observations");
        validate_allocation(capacity, actions_count, sizeof(float), "policy logits");
        validate_allocation(capacity, hidden_count, sizeof(float), "policy hidden activations");
        validate_allocation(capacity, output_count, sizeof(float), "actor-critic output");
        try {
        const int output_size = network_output_size();
        check_cublas(cublasCreate(&cublas), "create cuBLAS handle");
        if (config.matmul_precision == "tf32") compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
        else if (config.matmul_precision == "bf16") compute_type = CUBLAS_COMPUTE_32F_FAST_16BF;
        else if (config.matmul_precision != "fp32") {
            throw std::invalid_argument("matmul precision must be fp32, tf32, or bf16");
        }
        const int hidden = config.hidden_size;
        const auto add_layer = [&](std::vector<Dense>& group, int in, int out, bool hidden_layer) {
            Dense layer{};
            layer.in = in;
            layer.out = out;
            check_cuda(cudaMalloc(&layer.w, sizeof(float) * layer.weights()), "allocate layer weights");
            check_cuda(cudaMalloc(&layer.b, sizeof(float) * out), "allocate layer bias");
            allocate_optimizer_tensor(layer.w, layer.gw, layer.m1w, layer.m2w, layer.weights());
            allocate_optimizer_tensor(layer.b, layer.gb, layer.m1b, layer.m2b, static_cast<std::size_t>(out));
            const bool shared_output = !hidden_layer && !separate_heads();
            if (!shared_output) {  // the shared output writes straight into actor_critic_output
                check_cuda(cudaMalloc(&layer.act, sizeof(float) * capacity * out), "allocate layer activations");
            }
            if (hidden_layer) {
                check_cuda(cudaMalloc(&layer.upstream, sizeof(float) * capacity * out), "allocate layer upstream gradients");
            }
            if (!shared_output) {
                check_cuda(cudaMalloc(&layer.grad, sizeof(float) * capacity * out), "allocate layer gradients");
            }
            group.push_back(layer);
        };
        for (int index = 0; index < config.shared_layers; ++index) {
            add_layer(trunk, index == 0 ? config.observation_size : hidden, hidden, true);
        }
        if (separate_heads()) {
            for (int index = 0; index < config.head_layers; ++index) add_layer(policy_head, hidden, hidden, true);
            for (int index = 0; index < config.head_layers; ++index) add_layer(value_head, hidden, hidden, true);
            add_layer(outputs, hidden, output_size - 1, false);
            add_layer(outputs, hidden, 1, false);
            check_cuda(cudaMalloc(&value_trunk_gradient, sizeof(float) * capacity * hidden),
                       "allocate value head trunk gradient");
        } else {
            add_layer(outputs, hidden, output_size, false);
        }
        {
            std::vector<const float*> gradients;
            std::vector<std::size_t> counts;
            for (Dense* layer : all_layers()) {
                gradients.push_back(layer->gw);
                counts.push_back(layer->weights());
                gradients.push_back(layer->gb);
                counts.push_back(static_cast<std::size_t>(layer->out));
            }
            gradient_tensor_count = static_cast<int>(gradients.size());
            check_cuda(cudaMalloc(&device_gradient_list, sizeof(float*) * gradients.size()), "allocate gradient list");
            check_cuda(cudaMalloc(&device_gradient_counts, sizeof(std::size_t) * counts.size()), "allocate gradient counts");
            check_cuda(cudaMemcpy(device_gradient_list, gradients.data(), sizeof(float*) * gradients.size(),
                                  cudaMemcpyHostToDevice), "upload gradient list");
            check_cuda(cudaMemcpy(device_gradient_counts, counts.data(), sizeof(std::size_t) * counts.size(),
                                  cudaMemcpyHostToDevice), "upload gradient counts");
        }
        check_cuda(cudaMalloc(&actor_critic_output, sizeof(float) * capacity * output_size), "allocate actor-critic output");        check_cuda(cudaMalloc(&actor_critic_output, sizeof(float) * capacity * output_size), "allocate actor-critic output");
        if (parametric()) {
            check_cuda(cudaMalloc(&parametric_policy_output,
                                  sizeof(float) * capacity * (config.action_count + 1)),
                       "allocate parametric policy output");
            check_cuda(cudaMalloc(&parametric_policy_gradients,
                                  sizeof(float) * capacity * (config.action_count + 1)),
                       "allocate parametric policy gradients");
            check_cuda(cudaMalloc(&action_features,
                                  sizeof(float) * config.action_count * config.action_feature_size),
                       "allocate parametric action features");
            check_cuda(cudaMalloc(&action_features_t,
                                  sizeof(float) * config.action_count * config.action_feature_size),
                       "allocate transposed action features");
        }
        check_cuda(cudaMalloc(&ones_vector, sizeof(float) * capacity), "allocate ones vector");
        {
            std::vector<float> host_ones(capacity, 1.0F);
            check_cuda(cudaMemcpy(ones_vector, host_ones.data(), sizeof(float) * capacity, cudaMemcpyHostToDevice),
                       "upload ones vector");
        }
        check_cuda(cudaMalloc(&gradient_partial_sums, sizeof(float) * kGradNormBlocks), "allocate gradient partial sums");
        check_cuda(cudaMalloc(&logits, sizeof(float) * capacity * config.action_count), "allocate policy logits");
        check_cuda(cudaMalloc(&actions, sizeof(std::int64_t) * capacity), "allocate sampled actions");
        check_cuda(cudaMalloc(&log_probabilities, sizeof(float) * capacity), "allocate log probabilities");
        check_cuda(cudaMalloc(&values, sizeof(float) * capacity), "allocate values");
        check_cuda(cudaMalloc(&entropies, sizeof(float) * capacity), "allocate entropies");

        check_cuda(cudaMalloc(&train_observations, sizeof(float) * capacity * config.observation_size), "allocate training observations");
        check_cuda(cudaMalloc(&train_masks, sizeof(std::uint8_t) * capacity * config.action_count), "allocate training masks");
        check_cuda(cudaMalloc(&train_actions, sizeof(std::int64_t) * capacity), "allocate training actions");
        check_cuda(cudaMalloc(&train_tables, sizeof(std::int32_t) * capacity), "allocate training feature tables");
        check_cuda(cudaMalloc(&train_old_log_probabilities, sizeof(float) * capacity), "allocate training old log probabilities");
        check_cuda(cudaMalloc(&train_old_values, sizeof(float) * capacity), "allocate training old values");
        check_cuda(cudaMalloc(&train_advantages, sizeof(float) * capacity), "allocate training advantages");
        check_cuda(cudaMalloc(&train_returns, sizeof(float) * capacity), "allocate training returns");
        check_cuda(cudaMalloc(&output_gradients, sizeof(float) * capacity * output_size), "allocate output gradients");
        check_cuda(cudaMalloc(&gradient_square_sum, sizeof(float)), "allocate gradient norm accumulator");
        check_cuda(cudaMalloc(&metric_sums, sizeof(float) * kMetricCount), "allocate PPO metric sums");
        check_cuda(cudaMalloc(&invalid_rollout, sizeof(int)), "allocate PPO finite guard");
        check_cuda(cudaMalloc(&observation_mean, sizeof(float) * config.observation_size),
                   "allocate observation mean");
        check_cuda(cudaMalloc(&observation_variance, sizeof(float) * config.observation_size),
                   "allocate observation variance");
        check_cuda(cudaMalloc(&observation_inverse_standard_deviation,
                              sizeof(float) * config.observation_size),
                   "allocate observation inverse standard deviation");
        check_cuda(cudaMalloc(&observation_batch_mean, sizeof(double) * config.observation_size),
                   "allocate observation batch mean");
        check_cuda(cudaMalloc(&observation_batch_m2, sizeof(double) * config.observation_size),
                   "allocate observation batch M2");
        check_cuda(cudaMalloc(&normalized_observations,
                              sizeof(float) * capacity * config.observation_size),
                   "allocate normalized observations");
        reset_observation_statistics(nullptr);

        std::mt19937_64 random(seed);
        // Hidden layers first (trunk, policy head, value head), then the outputs: for the
        // original network the same draws in the same order as before.
        std::vector<Dense*> hidden_layers;
        for (auto* group : {&trunk, &policy_head, &value_head}) {
            for (auto& layer : *group) hidden_layers.push_back(&layer);
        }
        if (config.orthogonal_initialization) {
            const float hidden_gain = std::sqrt(2.0F);
            for (Dense* layer : hidden_layers) {
                upload_matrix(layer->w, orthogonal_matrix(layer->out, layer->in, hidden_gain, random));
            }
            if (separate_heads()) {
                auto policy_weights = orthogonal_matrix(outputs[0].out, hidden, 1.0F, random);
                for (float& weight : policy_weights) weight *= 0.01F;  // near-uniform policy at the start
                upload_matrix(outputs[0].w, policy_weights);
                upload_matrix(outputs[1].w, orthogonal_matrix(1, hidden, 1.0F, random));
            } else {
                auto output_weights = orthogonal_matrix(output_size, hidden, 1.0F, random);
                // Policy (or parametric query) rows start near-uniform; the value
                // row keeps unit gain.
                for (int row = 0; row + 1 < output_size; ++row) {
                    for (int column = 0; column < hidden; ++column) {
                        output_weights[static_cast<std::size_t>(row) * hidden + column] *= 0.01F;
                    }
                }
                upload_matrix(outputs[0].w, output_weights);
            }
        } else {
            for (Dense* layer : hidden_layers) initialize_matrix(layer->w, layer->out, layer->in, random);
            for (Dense& layer : outputs) initialize_matrix(layer.w, layer.out, layer.in, random, 0.01F);
        }
        for (Dense* layer : all_layers()) {
            check_cuda(cudaMemset(layer->b, 0, sizeof(float) * layer->out), "zero layer bias");
        }
        } catch (...) {
            release();
            throw;
        }
    }

    static void allocate_optimizer_tensor(
        float* parameter,
        float*& gradient,
        float*& first_moment,
        float*& second_moment,
        std::size_t count) {
        static_cast<void>(parameter);
        check_cuda(cudaMalloc(&gradient, sizeof(float) * count), "allocate parameter gradient");
        check_cuda(cudaMalloc(&first_moment, sizeof(float) * count), "allocate Adam first moment");
        check_cuda(cudaMalloc(&second_moment, sizeof(float) * count), "allocate Adam second moment");
        check_cuda(cudaMemset(first_moment, 0, sizeof(float) * count), "zero Adam first moment");
        check_cuda(cudaMemset(second_moment, 0, sizeof(float) * count), "zero Adam second moment");
    }

    static void initialize_matrix(
        float* destination,
        int rows,
        int columns,
        std::mt19937_64& random,
        float override_standard_deviation = 0.0F) {
        const float deviation = override_standard_deviation > 0.0F
            ? override_standard_deviation
            : std::sqrt(2.0F / static_cast<float>(rows + columns));
        std::normal_distribution<float> distribution(0.0F, deviation);
        std::vector<float> host(static_cast<std::size_t>(rows) * columns);
        for (float& value : host) value = distribution(random);
        check_cuda(cudaMemcpy(destination, host.data(), sizeof(float) * host.size(),
                              cudaMemcpyHostToDevice), "initialize network matrix");
    }

    // Row-major [rows, columns] with orthonormal rows (rows <= columns) or
    // orthonormal columns (rows > columns), scaled by gain. Modified
    // Gram-Schmidt with one re-orthogonalization pass, in double.
    static std::vector<float> orthogonal_matrix(
        int rows,
        int columns,
        float gain,
        std::mt19937_64& random) {
        const auto tall = static_cast<std::size_t>(std::max(rows, columns));
        const auto narrow = static_cast<std::size_t>(std::min(rows, columns));
        std::normal_distribution<double> distribution(0.0, 1.0);
        std::vector<double> basis(tall * narrow);
        for (double& value : basis) value = distribution(random);
        for (std::size_t vector = 0; vector < narrow; ++vector) {
            double* current = basis.data() + vector * tall;
            for (int pass = 0; pass < 2; ++pass) {
                for (std::size_t previous = 0; previous < vector; ++previous) {
                    const double* other = basis.data() + previous * tall;
                    double dot = 0.0;
                    for (std::size_t index = 0; index < tall; ++index) dot += other[index] * current[index];
                    for (std::size_t index = 0; index < tall; ++index) current[index] -= dot * other[index];
                }
            }
            double norm = 0.0;
            for (std::size_t index = 0; index < tall; ++index) norm += current[index] * current[index];
            norm = std::sqrt(norm);
            for (std::size_t index = 0; index < tall; ++index) current[index] /= norm;
        }
        std::vector<float> result(static_cast<std::size_t>(rows) * columns);
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                const double value = rows >= columns
                    ? basis[static_cast<std::size_t>(column) * tall + row]
                    : basis[static_cast<std::size_t>(row) * tall + column];
                result[static_cast<std::size_t>(row) * columns + column] =
                    gain * static_cast<float>(value);
            }
        }
        return result;
    }

    static void upload_matrix(float* destination, const std::vector<float>& host) {
        check_cuda(cudaMemcpy(destination, host.data(), sizeof(float) * host.size(),
                              cudaMemcpyHostToDevice), "initialize network matrix");
    }

    void reset_observation_statistics(cudaStream_t stream) {
        const std::vector<float> zeros(static_cast<std::size_t>(config.observation_size), 0.0F);
        const std::vector<float> ones(static_cast<std::size_t>(config.observation_size), 1.0F);
        upload_observation_statistics(zeros.data(), ones.data(), stream);
        check_cuda(cudaStreamSynchronize(stream), "reset observation normalizer");
        observation_count = 0;
    }

    // Host pointers must stay valid until the stream is synchronized.
    void upload_observation_statistics(const float* mean, const float* variance, cudaStream_t stream) {
        const std::size_t bytes = sizeof(float) * config.observation_size;
        check_cuda(cudaMemcpyAsync(observation_mean, mean, bytes, cudaMemcpyHostToDevice, stream),
                   "upload observation mean");
        check_cuda(cudaMemcpyAsync(observation_variance, variance, bytes, cudaMemcpyHostToDevice, stream),
                   "upload observation variance");
        refresh_inverse_standard_deviation_kernel<<<blocks_for(config.observation_size), kThreads, 0, stream>>>(
            observation_variance, observation_inverse_standard_deviation,
            config.observation_size, config.observation_epsilon);
        check_cuda(cudaGetLastError(), "refresh observation normalizer");
    }

    void merge_observation_statistics(const float* observations, std::size_t samples, cudaStream_t stream) {
        observation_moments_kernel<<<config.observation_size, kThreads, 0, stream>>>(
            observations, samples, config.observation_size,
            observation_batch_mean, observation_batch_m2);
        merge_observation_moments_kernel<<<blocks_for(config.observation_size), kThreads, 0, stream>>>(
            observation_batch_mean, observation_batch_m2,
            static_cast<double>(observation_count), static_cast<double>(samples),
            observation_mean, observation_variance, config.observation_size);
        refresh_inverse_standard_deviation_kernel<<<blocks_for(config.observation_size), kThreads, 0, stream>>>(
            observation_variance, observation_inverse_standard_deviation,
            config.observation_size, config.observation_epsilon);
        check_cuda(cudaGetLastError(), "merge observation normalizer statistics");
        observation_count += samples;
    }

    void release() noexcept {
        cudaFree(normalized_observations);
        cudaFree(observation_batch_m2);
        cudaFree(observation_batch_mean);
        cudaFree(observation_inverse_standard_deviation);
        cudaFree(observation_variance);
        cudaFree(observation_mean);
        cudaFree(invalid_rollout);
        cudaFree(metric_sums);
        cudaFree(gradient_square_sum);
        for (Dense* layer : all_layers()) {
            for (float* pointer : {layer->w, layer->b, layer->gw, layer->gb, layer->m1w, layer->m1b, layer->m2w,
                                   layer->m2b, layer->act, layer->upstream, layer->grad}) {
                cudaFree(pointer);
            }
        }
        trunk.clear();
        policy_head.clear();
        value_head.clear();
        outputs.clear();
        cudaFree(value_trunk_gradient);
        cudaFree(device_gradient_list);
        cudaFree(device_gradient_counts);
        cudaFree(output_gradients);
        cudaFree(train_returns);
        cudaFree(train_advantages);
        cudaFree(train_old_log_probabilities);
        cudaFree(train_old_values);
        cudaFree(train_actions);
        cudaFree(train_tables);
        cudaFree(train_masks);
        cudaFree(train_observations);
        cudaFree(entropies);
        cudaFree(values);
        cudaFree(log_probabilities);
        cudaFree(actions);
        cudaFree(logits);
        cudaFree(actor_critic_output);
        cudaFree(parametric_policy_output);
        cudaFree(parametric_policy_gradients);
        cudaFree(gradient_partial_sums);
        cudaFree(ones_vector);
        cudaFree(action_features_t);
        cudaFree(action_features);
        if (cublas != nullptr) cublasDestroy(cublas);
    }

    ~Impl() { release(); }

    void linear(
        const float* input,
        const float* weights,
        float* output,
        int batch,
        int input_size,
        int output_size) {
        constexpr float alpha = 1.0F;
        constexpr float beta = 0.0F;
        check_cublas(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            output_size, batch, input_size,
            &alpha, weights, CUDA_R_32F, input_size,
            input, CUDA_R_32F, input_size,
            &beta, output, CUDA_R_32F, output_size, compute_type, CUBLAS_GEMM_DEFAULT), "actor-critic matrix multiply");
    }

    // Returns the layer-1 input actually used (normalized copy or the caller's
    // buffer), which the backward pass needs for the layer-1 weight gradient.
    const float* forward_network(const float* input, int batch, cudaStream_t stream) {
        check_cublas(cublasSetStream(cublas, stream), "set actor-critic CUDA stream");
        const int hidden = config.hidden_size;
        const int output_size = network_output_size();
        if (normalizing()) {
            const std::size_t input_elements = static_cast<std::size_t>(batch) * config.observation_size;
            normalize_observations_kernel<<<blocks_for(input_elements), kThreads, 0, stream>>>(
                input, observation_mean, observation_inverse_standard_deviation,
                normalized_observations, input_elements, config.observation_size,
                config.observation_clip);
            input = normalized_observations;
        }
        const float* x = input;
        for (Dense& layer : trunk) {
            linear(x, layer.w, layer.act, batch, layer.in, layer.out);
            const std::size_t elements = static_cast<std::size_t>(batch) * layer.out;
            bias_tanh_kernel<<<blocks_for(elements), kThreads, 0, stream>>>(layer.act, layer.b, elements, layer.out);
            x = layer.act;
        }
        const auto output_layer = [&](const float* from, Dense& layer, float* destination) {
            linear(from, layer.w, destination, batch, layer.in, layer.out);
            const std::size_t elements = static_cast<std::size_t>(batch) * layer.out;
            bias_kernel<<<blocks_for(elements), kThreads, 0, stream>>>(destination, layer.b, elements, layer.out);
        };
        if (!separate_heads()) {
            output_layer(x, outputs[0], actor_critic_output);
        } else {
            for (auto* head : {&policy_head, &value_head}) {
                const float* h = x;
                for (Dense& layer : *head) {
                    linear(h, layer.w, layer.act, batch, layer.in, layer.out);
                    const std::size_t elements = static_cast<std::size_t>(batch) * layer.out;
                    bias_tanh_kernel<<<blocks_for(elements), kThreads, 0, stream>>>(layer.act, layer.b, elements, layer.out);
                    h = layer.act;
                }
                Dense& out = head == &policy_head ? outputs[0] : outputs[1];
                output_layer(h, out, out.act);
            }
            const std::size_t elements = static_cast<std::size_t>(batch) * output_size;
            pack_heads_kernel<<<blocks_for(elements), kThreads, 0, stream>>>(
                outputs[0].act, outputs[1].act, actor_critic_output, static_cast<std::size_t>(batch), output_size);
        }
        static_cast<void>(hidden);
        return input;
    }

    // Gradients of every layer from output_gradients ([batch, outputs], filled by the
    // PPO objective), back to the network input.
    void backward_network(const float* network_input, int batch, cudaStream_t stream) {
        const std::size_t samples = static_cast<std::size_t>(batch);
        const auto dense = [&](Dense& layer, const float* input, const float* out_grad, float* input_upstream) {
            weight_gradient(input, out_grad, layer.gw, batch, layer.in, layer.out);
            constexpr float one = 1.0F;
            constexpr float zero = 0.0F;
            check_cublas(cublasSgemv(
                cublas, CUBLAS_OP_N, layer.out, batch, &one, out_grad, layer.out, ones_vector, 1, &zero, layer.gb, 1),
                "actor-critic bias gradient");
            if (input_upstream != nullptr) input_gradient(layer.w, out_grad, input_upstream, batch, layer.in, layer.out);
        };
        const auto through_tanh = [&](Dense& layer) {
            const std::size_t elements = samples * layer.out;
            tanh_backward_kernel<<<blocks_for(elements), kThreads, 0, stream>>>(
                layer.upstream, layer.act, layer.grad, elements);
        };
        Dense& top = trunk.back();
        if (!separate_heads()) {
            dense(outputs[0], top.act, output_gradients, top.upstream);
        } else {
            const int output_size = network_output_size();
            const std::size_t elements = samples * output_size;
            unpack_heads_kernel<<<blocks_for(elements), kThreads, 0, stream>>>(
                output_gradients, outputs[0].grad, outputs[1].grad, samples, output_size);
            const auto head_backward = [&](std::vector<Dense>& head, Dense& out, float* trunk_target) {
                dense(out, head.back().act, out.grad, head.back().upstream);
                for (int index = static_cast<int>(head.size()) - 1; index >= 0; --index) {
                    through_tanh(head[static_cast<std::size_t>(index)]);
                    const float* input = index == 0 ? top.act : head[static_cast<std::size_t>(index) - 1].act;
                    float* target = index == 0 ? trunk_target : head[static_cast<std::size_t>(index) - 1].upstream;
                    dense(head[static_cast<std::size_t>(index)], input, head[static_cast<std::size_t>(index)].grad, target);
                }
            };
            head_backward(policy_head, outputs[0], top.upstream);
            head_backward(value_head, outputs[1], value_trunk_gradient);
            const std::size_t top_elements = samples * top.out;
            add_in_place_kernel<<<blocks_for(top_elements), kThreads, 0, stream>>>(
                top.upstream, value_trunk_gradient, top_elements);
        }
        for (int index = static_cast<int>(trunk.size()) - 1; index >= 0; --index) {
            Dense& layer = trunk[static_cast<std::size_t>(index)];
            through_tanh(layer);
            const float* input = index == 0 ? network_input : trunk[static_cast<std::size_t>(index) - 1].act;
            dense(layer, input, layer.grad, index == 0 ? nullptr : trunk[static_cast<std::size_t>(index) - 1].upstream);
        }
    }

    float* materialize_policy_output(int batch, cudaStream_t stream, const std::int32_t* tables = nullptr) {
        if (!parametric()) return actor_critic_output;
        if (!action_features_initialized) {
            throw std::logic_error("parametric policy action features have not been installed");
        }
        const std::size_t shared_bytes =
            sizeof(float) * static_cast<std::size_t>(config.action_feature_size + 1);
        parametric_policy_output_kernel<<<static_cast<unsigned int>(batch),
                                          kThreads, shared_bytes, stream>>>(
            actor_critic_output, action_features_t, tables, feature_tables, static_cast<std::size_t>(batch),
            config.action_count, config.action_feature_size, parametric_policy_output);
        return parametric_policy_output;
    }

    void weight_gradient(
        const float* input,
        const float* output_gradient,
        float* weight_gradient,
        int batch,
        int input_size,
        int output_size) {
        constexpr float alpha = 1.0F;
        constexpr float beta = 0.0F;
        check_cublas(cublasGemmEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            input_size, output_size, batch,
            &alpha, input, CUDA_R_32F, input_size,
            output_gradient, CUDA_R_32F, output_size,
            &beta, weight_gradient, CUDA_R_32F, input_size, compute_type, CUBLAS_GEMM_DEFAULT),
            "actor-critic weight gradient");
    }

    void input_gradient(
        const float* weights,
        const float* output_gradient,
        float* input_gradient,
        int batch,
        int input_size,
        int output_size) {
        constexpr float alpha = 1.0F;
        constexpr float beta = 0.0F;
        check_cublas(cublasGemmEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            input_size, batch, output_size,
            &alpha, weights, CUDA_R_32F, input_size,
            output_gradient, CUDA_R_32F, output_size,
            &beta, input_gradient, CUDA_R_32F, input_size, compute_type, CUBLAS_GEMM_DEFAULT),
            "actor-critic input gradient");
    }
};

GpuActorCritic::GpuActorCritic(
    std::size_t capacity,
    ActorCriticConfig config,
    std::uint64_t initialization_seed)
    : impl_(std::make_unique<Impl>(capacity, config, initialization_seed)) {}

GpuActorCritic::~GpuActorCritic() = default;
GpuActorCritic::GpuActorCritic(GpuActorCritic&&) noexcept = default;
GpuActorCritic& GpuActorCritic::operator=(GpuActorCritic&&) noexcept = default;

std::size_t GpuActorCritic::capacity() const noexcept { return impl_->capacity; }

double GpuActorCritic::debug_backprop_relative_error(std::size_t batch, std::uint64_t seed) {
    auto& impl = *impl_;
    if (batch == 0 || batch > impl.capacity) throw std::invalid_argument("debug batch must fit the capacity");
    const cudaStream_t stream = nullptr;
    const int rows = static_cast<int>(batch);
    const int output_size = impl.network_output_size();
    std::mt19937_64 random(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    std::vector<float> inputs(batch * static_cast<std::size_t>(impl.config.observation_size));
    for (float& value : inputs) value = uniform(random);
    std::vector<float> weights(batch * static_cast<std::size_t>(output_size));
    for (float& value : weights) value = uniform(random);
    check_cuda(cudaMemcpy(impl.train_observations, inputs.data(), sizeof(float) * inputs.size(), cudaMemcpyHostToDevice),
               "upload debug inputs");
    std::vector<float> output(weights.size());
    const auto objective = [&]() {
        static_cast<void>(impl.forward_network(impl.train_observations, rows, stream));
        check_cuda(cudaMemcpy(output.data(), impl.actor_critic_output, sizeof(float) * output.size(),
                              cudaMemcpyDeviceToHost), "download debug output");
        double total = 0.0;
        for (std::size_t index = 0; index < output.size(); ++index) total += static_cast<double>(weights[index]) * output[index];
        return total;
    };
    const float* network_input = impl.forward_network(impl.train_observations, rows, stream);
    check_cuda(cudaMemcpy(impl.output_gradients, weights.data(), sizeof(float) * weights.size(), cudaMemcpyHostToDevice),
               "upload debug output gradient");
    impl.backward_network(network_input, rows, stream);
    check_cuda(cudaDeviceSynchronize(), "debug backward");
    double worst = 0.0;
    const auto probe = [&](float* parameters, const float* gradients, std::size_t count) {
        for (int sample = 0; sample < 3; ++sample) {
            const std::size_t index = std::uniform_int_distribution<std::size_t>(0, count - 1)(random);
            float analytic = 0.0F;
            float original = 0.0F;
            check_cuda(cudaMemcpy(&analytic, gradients + index, sizeof(float), cudaMemcpyDeviceToHost), "read gradient");
            check_cuda(cudaMemcpy(&original, parameters + index, sizeof(float), cudaMemcpyDeviceToHost), "read parameter");
            constexpr float step = 1e-2F;
            const float plus = original + step, minus = original - step;
            check_cuda(cudaMemcpy(parameters + index, &plus, sizeof(float), cudaMemcpyHostToDevice), "nudge parameter");
            const double up = objective();
            check_cuda(cudaMemcpy(parameters + index, &minus, sizeof(float), cudaMemcpyHostToDevice), "nudge parameter");
            const double down = objective();
            check_cuda(cudaMemcpy(parameters + index, &original, sizeof(float), cudaMemcpyHostToDevice), "restore parameter");
            const double numeric = (up - down) / (2.0 * step);
            const double error = std::abs(numeric - analytic) / std::max(1e-2, std::abs(numeric) + std::abs(analytic));
            worst = std::max(worst, error);
        }
    };
    for (auto* layer : impl.all_layers()) {
        probe(layer->w, layer->gw, layer->weights());
        probe(layer->b, layer->gb, static_cast<std::size_t>(layer->out));
    }
    return worst;
}

std::size_t GpuActorCritic::parameter_count() const noexcept {
    std::size_t count = 0;
    for (const auto* group : {&impl_->trunk, &impl_->policy_head, &impl_->value_head, &impl_->outputs}) {
        for (const auto& layer : *group) count += layer.weights() + static_cast<std::size_t>(layer.out);
    }
    return count;
}

const ActorCriticConfig& GpuActorCritic::config() const noexcept { return impl_->config; }

void GpuActorCritic::set_action_features(
    std::span<const float> features,
    void* stream) {
    set_action_feature_tables(features, 1, stream);
}

int GpuActorCritic::action_feature_tables() const noexcept { return impl_->feature_tables; }

void GpuActorCritic::set_action_feature_tables(
    std::span<const float> features,
    int tables,
    void* stream) {
    if (!impl_->parametric()) {
        throw std::logic_error("action features require a parametric actor-critic config");
    }
    if (tables <= 0) throw std::invalid_argument("at least one action feature table is required");
    const std::size_t expected = static_cast<std::size_t>(tables) * impl_->config.action_count *
        impl_->config.action_feature_size;
    if (tables != impl_->feature_tables) {
        check_cuda(cudaFree(impl_->action_features), "release parametric action features");
        check_cuda(cudaFree(impl_->action_features_t), "release transposed action features");
        impl_->action_features = nullptr;
        impl_->action_features_t = nullptr;
        check_cuda(cudaMalloc(&impl_->action_features, sizeof(float) * expected), "allocate parametric action features");
        check_cuda(cudaMalloc(&impl_->action_features_t, sizeof(float) * expected), "allocate transposed action features");
        impl_->feature_tables = tables;
    }
    if (features.size() != expected ||
        !std::all_of(features.begin(), features.end(), [](float value) { return std::isfinite(value); })) {
        throw std::invalid_argument("parametric action feature tensor has the wrong shape or non-finite values");
    }
    const int A = impl_->config.action_count;
    const int F = impl_->config.action_feature_size;
    std::vector<float> transposed(expected);
    for (int t = 0; t < tables; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * A * F;
        for (int a = 0; a < A; ++a) {
            for (int f = 0; f < F; ++f) {
                transposed[base + static_cast<std::size_t>(f) * A + a] =
                    features[base + static_cast<std::size_t>(a) * F + f];
            }
        }
    }
    check_cuda(cudaMemcpyAsync(impl_->action_features, features.data(), sizeof(float) * features.size(),
                               cudaMemcpyHostToDevice, as_stream(stream)),
               "upload parametric action features");
    check_cuda(cudaMemcpyAsync(impl_->action_features_t, transposed.data(), sizeof(float) * transposed.size(),
                               cudaMemcpyHostToDevice, as_stream(stream)),
               "upload transposed parametric action features");
    check_cuda(cudaStreamSynchronize(as_stream(stream)), "synchronize transposed action features upload");
    impl_->action_features_initialized = true;
}

GpuPolicyOutputView GpuActorCritic::forward(
    const float* device_observations,
    const std::uint8_t* device_action_masks,
    std::size_t environment_count,
    std::uint64_t sampling_seed,
    std::uint64_t sampling_step,
    bool deterministic,
    void* stream,
    const std::int32_t* device_feature_tables) {
    if (device_observations == nullptr || device_action_masks == nullptr) {
        throw std::invalid_argument("policy input pointers cannot be null");
    }
    if (environment_count == 0 || environment_count > impl_->capacity) {
        throw std::invalid_argument("environment_count exceeds policy capacity");
    }
    const auto cuda_stream = as_stream(stream);
    const int batch = static_cast<int>(environment_count);
    impl_->forward_network(device_observations, batch, cuda_stream);
    const float* policy_output = impl_->materialize_policy_output(batch, cuda_stream, device_feature_tables);
    masked_sample_kernel<<<blocks_for(environment_count), kThreads, 0, cuda_stream>>>(
        policy_output, device_action_masks, environment_count,
        impl_->config.action_count, sampling_seed, sampling_step, deterministic,
        impl_->logits, impl_->actions, impl_->log_probabilities,
        impl_->values, impl_->entropies);
    check_cuda(cudaGetLastError(), "launch actor-critic inference kernels");
    return {impl_->logits, impl_->actions, impl_->log_probabilities,
            impl_->values, impl_->entropies, environment_count};
}

PpoUpdateMetrics GpuActorCritic::update_ppo(
    const GpuRolloutView& rollout,
    const PpoUpdateConfig& update_config,
    std::uint64_t shuffle_seed,
    void* stream) {
    if (rollout.sample_count == 0 || !rollout.observations || !rollout.action_masks ||
        !rollout.actions || !rollout.old_log_probabilities || !rollout.old_values ||
        !rollout.advantages || !rollout.returns) {
        throw std::invalid_argument("rollout view is incomplete");
    }
    if (update_config.epochs <= 0 || update_config.minibatch_size == 0 ||
        update_config.minibatch_size > impl_->capacity) {
        throw std::invalid_argument("PPO epochs/minibatch size are invalid for policy capacity");
    }
    validate_ppo_coefficients(update_config);
    const auto cuda_stream = as_stream(stream);
    check_cublas(cublasSetStream(impl_->cublas, cuda_stream), "set PPO CUDA stream");
    check_cuda(cudaMemsetAsync(impl_->invalid_rollout, 0, sizeof(int), cuda_stream),
               "clear PPO finite guard");
    validate_rollout_kernel<<<blocks_for(rollout.sample_count), kThreads, 0, cuda_stream>>>(
        rollout.observations, rollout.action_masks, rollout.actions,
        rollout.old_log_probabilities, rollout.old_values, rollout.advantages, rollout.returns,
        rollout.sample_count, impl_->config.observation_size, impl_->config.action_count,
        impl_->invalid_rollout);
    int invalid_rollout = 0;
    check_cuda(cudaMemcpyAsync(&invalid_rollout, impl_->invalid_rollout, sizeof(int),
                               cudaMemcpyDeviceToHost, cuda_stream),
               "download PPO finite guard");
    check_cuda(cudaStreamSynchronize(cuda_stream), "synchronize PPO finite guard");
    if (invalid_rollout != 0) {
        throw std::runtime_error("PPO rollout contains a non-finite value or invalid action");
    }
    check_cuda(cudaMemsetAsync(impl_->metric_sums, 0, sizeof(float) * kMetricCount, cuda_stream),
               "clear PPO metric sums");
    const int output_size = impl_->network_output_size();
    std::size_t minibatches = 0;
    int epochs_completed = 0;
    bool early_stopped = false;
    ScopedDeviceBuffer<std::size_t> device_permutation(rollout.sample_count);
    ScopedDeviceBuffer<float> sample_entropy(rollout.sample_count);
    ScopedDeviceBuffer<std::uint8_t> sample_decision(rollout.sample_count);
    ScopedDeviceBuffer<float> rollout_entropy(2);
    std::vector<std::size_t> host_permutation(rollout.sample_count);
    std::iota(host_permutation.begin(), host_permutation.end(), std::size_t{0});
    std::mt19937_64 shuffle_random(shuffle_seed);
    float previous_kl_sum = 0.0F;
    for (int epoch = 0; epoch < update_config.epochs; ++epoch) {
        std::shuffle(host_permutation.begin(), host_permutation.end(), shuffle_random);
        check_cuda(cudaMemcpyAsync(device_permutation.pointer, host_permutation.data(),
                                   sizeof(std::size_t) * host_permutation.size(),
                                   cudaMemcpyHostToDevice, cuda_stream),
                   "upload PPO Fisher-Yates permutation");

        for (std::size_t batch_offset = 0; batch_offset < rollout.sample_count;
             batch_offset += update_config.minibatch_size) {
            const std::size_t batch_size = std::min(update_config.minibatch_size,
                                                    rollout.sample_count - batch_offset);
            const int batch = static_cast<int>(batch_size);
            ++minibatches;
            gather_minibatch_kernel<<<static_cast<unsigned int>(batch_size), 128, 0, cuda_stream>>>(
                rollout.observations, rollout.action_masks, rollout.actions,
                rollout.old_log_probabilities, rollout.old_values,
                rollout.advantages, rollout.returns, rollout.feature_tables,
                device_permutation.pointer, batch_offset, batch_size,
                impl_->config.observation_size, impl_->config.action_count,
                impl_->train_observations, impl_->train_masks, impl_->train_actions,
                impl_->train_old_log_probabilities, impl_->train_old_values,
                impl_->train_advantages, impl_->train_returns, impl_->train_tables);
            const float* network_input = impl_->forward_network(impl_->train_observations, batch, cuda_stream);
            float* policy_output = impl_->materialize_policy_output(batch, cuda_stream, impl_->train_tables);
            float* policy_gradients = impl_->parametric()
                ? impl_->parametric_policy_gradients : impl_->output_gradients;
            ppo_output_gradient_kernel<<<blocks_for(batch_size), kThreads, 0, cuda_stream>>>(
                policy_output, impl_->train_masks, impl_->train_actions,
                impl_->train_old_log_probabilities, impl_->train_old_values,
                impl_->train_advantages, impl_->train_returns,
                batch_size, impl_->config.action_count, update_config.clip_range,
                update_config.value_clip_range,
                update_config.value_coefficient, update_config.entropy_coefficient,
                policy_gradients, impl_->metric_sums,
                epoch == 0 ? sample_entropy.pointer : nullptr,
                epoch == 0 ? sample_decision.pointer : nullptr,
                device_permutation.pointer, batch_offset);
            if (impl_->parametric()) {
                const std::size_t query_elements = batch_size * output_size;
                parametric_policy_gradient_kernel<<<blocks_for(query_elements), kThreads, 0, cuda_stream>>>(
                    impl_->parametric_policy_gradients, impl_->action_features, impl_->train_tables,
                    impl_->feature_tables, batch_size,
                    impl_->config.action_count, impl_->config.action_feature_size,
                    impl_->output_gradients);
            }

            impl_->backward_network(network_input, batch, cuda_stream);
            gradient_square_sum_stage1_kernel<<<kGradNormBlocks, kThreads, 0, cuda_stream>>>(
                impl_->device_gradient_list, impl_->device_gradient_counts, impl_->gradient_tensor_count,
                impl_->gradient_partial_sums);
            gradient_square_sum_stage2_kernel<<<1, kGradNormBlocks, 0, cuda_stream>>>(
                impl_->gradient_partial_sums, impl_->gradient_square_sum, impl_->metric_sums);

            ++impl_->optimizer_step;
            const float correction1 = 1.0F - std::pow(update_config.adam_beta1,
                                                       static_cast<float>(impl_->optimizer_step));
            const float correction2 = 1.0F - std::pow(update_config.adam_beta2,
                                                       static_cast<float>(impl_->optimizer_step));
            const auto apply_adam = [&](float* parameters, const float* gradients,
                                        float* moment1, float* moment2, std::size_t count) {
                adam_kernel<<<blocks_for(count), kThreads, 0, cuda_stream>>>(
                    parameters, gradients, moment1, moment2, count, impl_->gradient_square_sum,
                    update_config.max_gradient_norm, update_config.learning_rate,
                    update_config.adam_beta1, update_config.adam_beta2, update_config.adam_epsilon,
                    correction1, correction2);
            };
            for (auto* layer : impl_->all_layers()) {
                apply_adam(layer->w, layer->gw, layer->m1w, layer->m2w, layer->weights());
                apply_adam(layer->b, layer->gb, layer->m1b, layer->m2b, static_cast<std::size_t>(layer->out));
            }
        }
        epochs_completed = epoch + 1;
        if (update_config.target_kl > 0.0F) {
            float cumulative_kl = 0.0F;
            check_cuda(cudaMemcpyAsync(&cumulative_kl, impl_->metric_sums + 3, sizeof(float),
                                       cudaMemcpyDeviceToHost, cuda_stream),
                       "download PPO KL for early stopping");
            check_cuda(cudaStreamSynchronize(cuda_stream), "synchronize PPO KL early stopping");
            const float mean_kl = (cumulative_kl - previous_kl_sum) /
                static_cast<float>(rollout.sample_count);
            previous_kl_sum = cumulative_kl;
            if (!std::isfinite(mean_kl)) {
                throw std::runtime_error("PPO KL became non-finite; optimizer update aborted");
            }
            if (mean_kl > update_config.target_kl) {
                early_stopped = true;
                break;
            }
        }
    }
    // Merge only after optimization so this rollout was collected and trained
    // with the same frozen statistics; the next rollout sees the new ones.
    if (impl_->config.observation_normalization) {
        impl_->merge_observation_statistics(rollout.observations, rollout.sample_count, cuda_stream);
    }
    // The rollout policy's entropy at its choice decisions: exactly, from the entropies the
    // acting policy recorded during collection; otherwise from the first epoch, whose
    // later minibatches already see an updated policy (an approximation).
    const float* measured_entropy = sample_entropy.pointer;
    if (rollout.entropies != nullptr) {
        decision_flags_kernel<<<blocks_for(rollout.sample_count), kThreads, 0, cuda_stream>>>(
            rollout.action_masks, impl_->config.action_count, rollout.sample_count, sample_decision.pointer);
        measured_entropy = rollout.entropies;
    }
    deterministic_decision_entropy_kernel<<<1, kThreads, 0, cuda_stream>>>(
        measured_entropy, sample_decision.pointer, rollout.sample_count, rollout_entropy.pointer);
    std::array<float, 2> rollout_entropy_host{};
    check_cuda(cudaMemcpyAsync(rollout_entropy_host.data(), rollout_entropy.pointer, sizeof(float) * 2,
                               cudaMemcpyDeviceToHost, cuda_stream), "download rollout decision entropy");
    check_cuda(cudaGetLastError(), "launch PPO update kernels");
    std::vector<float> metrics(kMetricCount);
    check_cuda(cudaMemcpyAsync(metrics.data(), impl_->metric_sums, sizeof(float) * metrics.size(),
                               cudaMemcpyDeviceToHost, cuda_stream), "download PPO metrics");
    check_cuda(cudaStreamSynchronize(cuda_stream), "synchronize PPO update");
    if (!std::all_of(metrics.begin(), metrics.end(),
                     [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("PPO metrics became non-finite; checkpoint was not written");
    }
    const float sample_visits = static_cast<float>(
        rollout.sample_count * static_cast<std::size_t>(epochs_completed));
    return {metrics[0] / sample_visits, metrics[1] / sample_visits,
            metrics[2] / sample_visits, metrics[3] / sample_visits,
            metrics[4] / sample_visits, metrics[5] / static_cast<float>(minibatches),
            metrics[6] / sample_visits,
            metrics[6] > 0.0F ? metrics[7] / metrics[6] : 0.0F,
            rollout_entropy_host[1] > 0.0F ? rollout_entropy_host[0] / rollout_entropy_host[1] : 0.0F,
            minibatches, epochs_completed, early_stopped};
}

namespace {

struct CheckpointHeader {
    std::array<char, 8> magic{};
    std::uint32_t version = 1;
    std::uint32_t observation_size = 0;
    std::uint32_t action_count = 0;
    std::uint32_t hidden_size = 0;
    std::uint64_t optimizer_step = 0;
    std::uint64_t parameter_count = 0;
};

struct CheckpointIntegrity {
    std::uint64_t payload_bytes = 0;
    std::uint64_t payload_checksum = 0;
};

struct CheckpointContract {
    std::array<char, 64> catalog_sha256{};
    std::array<char, 24> roster_version{};
    std::array<char, 32> observation_contract{};
    std::array<char, 32> action_contract{};
    std::uint32_t action_feature_size = 0;
    std::uint32_t universal_action_count = 0;
};

// Version 4+: follows the contract block. The running mean and variance
// (observation_size floats each) are appended to the checksummed payload.
struct CheckpointNormalizer {
    std::uint32_t enabled = 0;
    std::uint32_t reserved = 0;
    std::uint64_t count = 0;
    float clip = 0.0F;
    float epsilon = 0.0F;
};

constexpr std::uint32_t kCheckpointVersion = 4;
// Version 5: a non-default depth (ActorCriticConfig shared_layers / head_layers), recorded
// in the normalizer block's reserved field; the original network keeps version 4 and 0.
constexpr std::uint32_t kCheckpointLayersVersion = 5;

std::uint32_t architecture_code(const ActorCriticConfig& config) {
    if (config.shared_layers == 2 && config.head_layers == 0) return 0;
    return (1U << 16U) | static_cast<std::uint32_t>(config.shared_layers) |
           (static_cast<std::uint32_t>(config.head_layers) << 8U);
}

constexpr std::array<char, 8> kCheckpointMagic = {'T', '8', 'V', '2', 'P', 'P', 'O', '\0'};

std::uint64_t checkpoint_checksum(const std::vector<float>& payload) {
    constexpr std::uint64_t offset_basis = 14695981039346656037ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;
    std::uint64_t checksum = offset_basis;
    const auto* bytes = reinterpret_cast<const unsigned char*>(payload.data());
    const std::size_t byte_count = payload.size() * sizeof(float);
    for (std::size_t index = 0; index < byte_count; ++index) {
        checksum ^= bytes[index];
        checksum *= prime;
    }
    return checksum;
}

template <std::size_t Size>
std::array<char, Size> checkpoint_text(std::string_view value) {
    if (value.size() > Size) throw std::invalid_argument("checkpoint contract text is too long");
    std::array<char, Size> result{};
    std::copy(value.begin(), value.end(), result.begin());
    return result;
}

template <std::size_t Size>
std::string checkpoint_text(const std::array<char, Size>& value) {
    const auto end = std::find(value.begin(), value.end(), '\0');
    return std::string(value.begin(), end);
}

}  // namespace

void GpuActorCritic::save_checkpoint(const std::filesystem::path& path, void* stream) const {
    const auto cuda_stream = as_stream(stream);
    check_cuda(cudaStreamSynchronize(cuda_stream), "synchronize before checkpoint save");
    const auto& c = impl_->config;
    const std::size_t model_parameter_count = parameter_count();
    std::vector<float> payload;
    payload.reserve(model_parameter_count * 3);
    const auto append_tensor = [&](const float* device, std::size_t count) {
        const std::size_t offset = payload.size();
        payload.resize(offset + count);
        check_cuda(cudaMemcpy(payload.data() + offset, device, sizeof(float) * count,
                              cudaMemcpyDeviceToHost), "download checkpoint tensor");
    };
    const auto layers = impl_->all_layers();
    for (int part = 0; part < 3; ++part) {  // parameters, Adam first moments, Adam second moments
        for (auto* layer : layers) {
            append_tensor(part == 0 ? layer->w : part == 1 ? layer->m1w : layer->m2w, layer->weights());
            append_tensor(part == 0 ? layer->b : part == 1 ? layer->m1b : layer->m2b, static_cast<std::size_t>(layer->out));
        }
    }
    append_tensor(impl_->observation_mean, c.observation_size);
    append_tensor(impl_->observation_variance, c.observation_size);
    if (!std::all_of(payload.begin(), payload.end(),
                     [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("refusing to save checkpoint with non-finite tensors: " + path.string());
    }

    const std::uint32_t architecture = architecture_code(c);
    CheckpointHeader header{kCheckpointMagic, architecture == 0 ? kCheckpointVersion : kCheckpointLayersVersion,
                            static_cast<std::uint32_t>(c.observation_size),
                            static_cast<std::uint32_t>(c.action_count),
                            static_cast<std::uint32_t>(c.hidden_size),
                            impl_->optimizer_step, parameter_count()};
    const CheckpointContract contract{
        checkpoint_text<64>(c.catalog_sha256), checkpoint_text<24>(c.roster_version),
        checkpoint_text<32>(c.observation_contract), checkpoint_text<32>(c.action_contract),
        static_cast<std::uint32_t>(c.action_feature_size),
        static_cast<std::uint32_t>(c.universal_action_count)};
    const CheckpointNormalizer normalizer{
        c.observation_normalization ? 1U : 0U, architecture, impl_->observation_count,
        c.observation_clip, c.observation_epsilon};
    const CheckpointIntegrity integrity{
        static_cast<std::uint64_t>(payload.size() * sizeof(float)),
        checkpoint_checksum(payload)};
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    if (std::filesystem::exists(path)) {
        throw std::runtime_error("refusing to overwrite checkpoint: " + path.string());
    }
    auto temporary = path;
    temporary += ".tmp";
    std::error_code remove_error;
    std::filesystem::remove(temporary, remove_error);
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("could not open checkpoint for writing: " + temporary.string());
        output.write(reinterpret_cast<const char*>(&header), sizeof(header));
        output.write(reinterpret_cast<const char*>(&contract), sizeof(contract));
        output.write(reinterpret_cast<const char*>(&normalizer), sizeof(normalizer));
        output.write(reinterpret_cast<const char*>(&integrity), sizeof(integrity));
        output.write(reinterpret_cast<const char*>(payload.data()),
                     static_cast<std::streamsize>(payload.size() * sizeof(float)));
        output.flush();
        if (!output) throw std::runtime_error("checkpoint write failed: " + temporary.string());
    }
    std::filesystem::rename(temporary, path);
}

void GpuActorCritic::load_checkpoint(
    const std::filesystem::path& path,
    bool load_optimizer_state,
    void* stream) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("could not open checkpoint for reading: " + path.string());
    CheckpointHeader header{};
    input.read(reinterpret_cast<char*>(&header), sizeof(header));
    const auto& c = impl_->config;
    if (input && header.magic == kCheckpointMagic && header.version < 3) {
        throw std::runtime_error(
            "legacy fixed-action checkpoint is incompatible with the full-roster policy contract: " +
            path.string());
    }
    if (!input || header.magic != kCheckpointMagic ||
        (header.version != 3 && header.version != kCheckpointVersion && header.version != kCheckpointLayersVersion) ||
        header.observation_size != static_cast<std::uint32_t>(c.observation_size) ||
        header.action_count != static_cast<std::uint32_t>(c.action_count) ||
        header.hidden_size != static_cast<std::uint32_t>(c.hidden_size) ||
        header.parameter_count != parameter_count()) {
        throw std::runtime_error("checkpoint architecture/version mismatch: " + path.string());
    }
    CheckpointContract contract{};
    input.read(reinterpret_cast<char*>(&contract), sizeof(contract));
    if (!input || checkpoint_text(contract.catalog_sha256) != c.catalog_sha256 ||
        checkpoint_text(contract.roster_version) != c.roster_version ||
        checkpoint_text(contract.observation_contract) != c.observation_contract ||
        checkpoint_text(contract.action_contract) != c.action_contract ||
        contract.action_feature_size != static_cast<std::uint32_t>(c.action_feature_size) ||
        contract.universal_action_count != static_cast<std::uint32_t>(c.universal_action_count)) {
        throw std::runtime_error("checkpoint catalog/roster/action contract mismatch: " + path.string());
    }
    // Version 3 predates the normalizer: those weights were trained on raw
    // observations, so they load with normalization disabled.
    const bool has_normalizer = header.version >= 4;
    CheckpointNormalizer normalizer{};
    if (has_normalizer) {
        input.read(reinterpret_cast<char*>(&normalizer), sizeof(normalizer));
        if (!input || normalizer.enabled > 1 || normalizer.reserved != architecture_code(c) ||
            !std::isfinite(normalizer.clip) || normalizer.clip <= 0.0F ||
            !std::isfinite(normalizer.epsilon) || normalizer.epsilon <= 0.0F) {
            throw std::runtime_error("checkpoint observation normalizer block is invalid: " + path.string());
        }
    }
    const std::size_t model_parameter_count = parameter_count();
    const std::size_t normalizer_count =
        has_normalizer ? 2 * static_cast<std::size_t>(c.observation_size) : 0;
    const std::size_t payload_count = model_parameter_count * 3 + normalizer_count;
    CheckpointIntegrity integrity{};
    input.read(reinterpret_cast<char*>(&integrity), sizeof(integrity));
    if (!input || integrity.payload_bytes != payload_count * sizeof(float)) {
        throw std::runtime_error("checkpoint payload size mismatch: " + path.string());
    }
    std::vector<float> payload(payload_count);
    input.read(reinterpret_cast<char*>(payload.data()),
               static_cast<std::streamsize>(payload.size() * sizeof(float)));
    if (!input) throw std::runtime_error("checkpoint tensor is truncated: " + path.string());
    if (checkpoint_checksum(payload) != integrity.payload_checksum) {
        throw std::runtime_error("checkpoint checksum mismatch: " + path.string());
    }
    if (!std::all_of(payload.begin(), payload.end(),
                     [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("checkpoint contains non-finite tensors: " + path.string());
    }
    if (has_normalizer) {
        const float* variance = payload.data() + model_parameter_count * 3 + c.observation_size;
        if (!std::all_of(variance, variance + c.observation_size,
                         [](float value) { return value >= 0.0F; })) {
            throw std::runtime_error("checkpoint observation variance is negative: " + path.string());
        }
    }

    const auto cuda_stream = as_stream(stream);
    std::size_t payload_offset = 0;
    const auto upload_tensor = [&](float* device, std::size_t count, bool upload) {
        if (upload) {
            check_cuda(cudaMemcpyAsync(device, payload.data() + payload_offset, sizeof(float) * count,
                                       cudaMemcpyHostToDevice, cuda_stream), "upload checkpoint tensor");
        }
        payload_offset += count;
    };
    const auto layers = impl_->all_layers();
    for (int part = 0; part < 3; ++part) {
        const bool upload = part == 0 || load_optimizer_state;
        for (auto* layer : layers) {
            upload_tensor(part == 0 ? layer->w : part == 1 ? layer->m1w : layer->m2w, layer->weights(), upload);
            upload_tensor(part == 0 ? layer->b : part == 1 ? layer->m1b : layer->m2b,
                          static_cast<std::size_t>(layer->out), upload);
        }
    }
    if (load_optimizer_state) {
        impl_->optimizer_step = header.optimizer_step;
    } else {
        impl_->optimizer_step = 0;
        for (auto* layer : layers) {
            for (auto [pointer, count] : {std::pair{layer->m1w, layer->weights()}, std::pair{layer->m1b, std::size_t(layer->out)},
                                          std::pair{layer->m2w, layer->weights()}, std::pair{layer->m2b, std::size_t(layer->out)}}) {
                check_cuda(cudaMemsetAsync(pointer, 0, sizeof(float) * count, cuda_stream), "reset Adam state");
            }
        }
    }
    if (has_normalizer) {
        const float* mean = payload.data() + model_parameter_count * 3;
        impl_->config.observation_normalization = normalizer.enabled != 0;
        impl_->config.observation_clip = normalizer.clip;
        impl_->config.observation_epsilon = normalizer.epsilon;
        impl_->upload_observation_statistics(mean, mean + c.observation_size, cuda_stream);
        impl_->observation_count = normalizer.count;
    } else {
        impl_->config.observation_normalization = false;
        impl_->reset_observation_statistics(cuda_stream);
    }
    check_cuda(cudaStreamSynchronize(cuda_stream), "synchronize checkpoint load");
}

std::uint64_t GpuActorCritic::observation_count() const noexcept {
    return impl_->observation_count;
}

std::vector<float> GpuActorCritic::download_observation_statistics(void* stream) const {
    const auto size = static_cast<std::size_t>(impl_->config.observation_size);
    auto result = download(impl_->observation_mean, size, as_stream(stream), "download observation mean");
    const auto variance = download(
        impl_->observation_variance, size, as_stream(stream), "download observation variance");
    result.insert(result.end(), variance.begin(), variance.end());
    return result;
}

void GpuActorCritic::synchronize(void* stream) const {
    check_cuda(cudaStreamSynchronize(as_stream(stream)), "synchronize actor-critic");
}

std::vector<std::int64_t> GpuActorCritic::download_actions(
    std::size_t count, void* stream) const {
    if (count > impl_->capacity) throw std::invalid_argument("download count exceeds capacity");
    return download(impl_->actions, count, as_stream(stream), "download actions");
}

std::vector<float> GpuActorCritic::download_values(std::size_t count, void* stream) const {
    if (count > impl_->capacity) throw std::invalid_argument("download count exceeds capacity");
    return download(impl_->values, count, as_stream(stream), "download values");
}

std::vector<float> GpuActorCritic::download_log_probabilities(
    std::size_t count, void* stream) const {
    if (count > impl_->capacity) throw std::invalid_argument("download count exceeds capacity");
    return download(impl_->log_probabilities, count, as_stream(stream), "download log probabilities");
}

std::vector<float> GpuActorCritic::download_entropies(std::size_t count, void* stream) const {
    if (count > impl_->capacity) throw std::invalid_argument("download count exceeds capacity");
    return download(impl_->entropies, count, as_stream(stream), "download entropies");
}

namespace {

__global__ void gae_kernel(
    const float* rewards,
    const float* values,
    const std::uint8_t* terminated,
    const std::uint8_t* truncated,
    const float* next_values,
    std::size_t environments,
    std::size_t horizon,
    float gamma,
    float gae_lambda,
    float* advantages,
    float* returns) {
    const std::size_t environment = blockIdx.x * blockDim.x + threadIdx.x;
    if (environment >= environments) return;
    float next_advantage = 0.0F;
    for (std::size_t reverse = 0; reverse < horizon; ++reverse) {
        const std::size_t step = horizon - 1 - reverse;
        const std::size_t index = step * environments + environment;
        const bool time_limit = truncated[index] != 0;
        const float bootstrap_mask = terminated[index] && !time_limit ? 0.0F : 1.0F;
        const float trace_mask = terminated[index] || time_limit ? 0.0F : 1.0F;
        const float delta = rewards[index] + gamma * next_values[index] * bootstrap_mask - values[index];
        next_advantage = delta + gamma * gae_lambda * trace_mask * next_advantage;
        advantages[index] = next_advantage;
        returns[index] = next_advantage + values[index];
    }
}

__global__ void advantage_stats_kernel(
    const float* advantages,
    std::size_t count,
    double* block_sums,
    double* block_square_sums) {
    __shared__ double shared_sum[kThreads];
    __shared__ double shared_square_sum[kThreads];
    double local_sum = 0.0;
    double local_square_sum = 0.0;
    for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const double value = static_cast<double>(advantages[index]);
        local_sum += value;
        local_square_sum += value * value;
    }
    shared_sum[threadIdx.x] = local_sum;
    shared_square_sum[threadIdx.x] = local_square_sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
            shared_square_sum[threadIdx.x] += shared_square_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        block_sums[blockIdx.x] = shared_sum[0];
        block_square_sums[blockIdx.x] = shared_square_sum[0];
    }
}

__global__ void finalize_advantage_stats_kernel(
    const double* block_sums,
    const double* block_square_sums,
    int block_count,
    double* statistics) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double sum = 0.0;
    double square_sum = 0.0;
    for (int block = 0; block < block_count; ++block) {
        sum += block_sums[block];
        square_sum += block_square_sums[block];
    }
    statistics[0] = sum;
    statistics[1] = square_sum;
}

__global__ void normalize_advantages_kernel(
    float* advantages,
    std::size_t count,
    const double* statistics) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const double mean = statistics[0] / static_cast<double>(count);
    const double second_moment = statistics[1] / static_cast<double>(count);
    const double inverse_standard_deviation =
        1.0 / sqrt(fmax(second_moment - mean * mean, 1e-12));
    advantages[index] = static_cast<float>((static_cast<double>(advantages[index]) - mean) *
                                           inverse_standard_deviation);
}

__global__ void record_outcome_kernel(
    float* destination_rewards,
    std::uint8_t* destination_terminated,
    std::uint8_t* destination_truncated,
    float* destination_next_values,
    const float* rewards,
    const std::uint8_t* terminated,
    const std::uint8_t* truncated,
    const float* next_values,
    float reward_scale,
    std::size_t count) {
    const std::size_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= count) return;
    destination_rewards[lane] = rewards[lane] * reward_scale;
    destination_terminated[lane] = terminated[lane];
    destination_truncated[lane] = truncated[lane];
    destination_next_values[lane] = next_values[lane];
}

// Carries each environment's discounted return across rollouts (reset at
// episode ends) and records it per sample for the variance estimate.
__global__ void discounted_return_kernel(
    const float* rewards,
    const std::uint8_t* terminated,
    const std::uint8_t* truncated,
    std::size_t environments,
    std::size_t horizon,
    float gamma,
    float* discounted_returns,
    float* return_samples) {
    const std::size_t environment = blockIdx.x * blockDim.x + threadIdx.x;
    if (environment >= environments) return;
    float running = discounted_returns[environment];
    for (std::size_t step = 0; step < horizon; ++step) {
        const std::size_t index = step * environments + environment;
        running = running * gamma + rewards[index];
        return_samples[index] = running;
        if (terminated[index] || truncated[index]) running = 0.0F;
    }
    discounted_returns[environment] = running;
}

__global__ void scale_rewards_kernel(float* rewards, std::size_t count, float scale, float clip) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    rewards[index] = fminf(clip, fmaxf(-clip, rewards[index] * scale));
}

}  // namespace

struct GpuRolloutBuffer::Impl {
    std::size_t environments;
    std::size_t rollout_horizon;
    std::size_t samples;
    ActorCriticConfig config;
    float* observations = nullptr;
    std::uint8_t* action_masks = nullptr;
    std::int64_t* actions = nullptr;
    float* old_log_probabilities = nullptr;
    float* old_values = nullptr;
    float* rewards = nullptr;
    std::uint8_t* terminated = nullptr;
    std::uint8_t* truncated = nullptr;
    float* next_values = nullptr;
    float* advantages = nullptr;
    float* returns = nullptr;
    std::int32_t* feature_tables = nullptr;
    float* entropies = nullptr;
    std::vector<std::uint8_t> entropy_recorded;  // per step
    double* advantage_statistics = nullptr;
    double* advantage_block_sums = nullptr;
    double* advantage_block_square_sums = nullptr;
    int advantage_reduction_blocks = 0;
    float* discounted_returns = nullptr;
    float* return_samples = nullptr;
    std::uint64_t return_count = 0;
    double return_mean = 0.0;
    double return_variance = 1.0;

    Impl(std::size_t environment_count, std::size_t horizon, ActorCriticConfig network_config)
        : environments(environment_count), rollout_horizon(horizon),
          samples(checked_rollout_samples(environment_count, horizon)),
          config(network_config),
          advantage_reduction_blocks(std::min(blocks_for(samples), 1024)) {
        validate_actor_config(config);
        validate_allocation(samples, static_cast<std::size_t>(config.observation_size),
                            sizeof(float), "rollout observations");
        validate_allocation(samples, static_cast<std::size_t>(config.action_count),
                            sizeof(std::uint8_t), "rollout action masks");
        validate_allocation(samples, 1, sizeof(std::int64_t), "rollout actions");
        try {
        check_cuda(cudaMalloc(&observations, sizeof(float) * samples * config.observation_size),
                   "allocate rollout observations");
        check_cuda(cudaMalloc(&action_masks, sizeof(std::uint8_t) * samples * config.action_count),
                   "allocate rollout action masks");
        check_cuda(cudaMalloc(&actions, sizeof(std::int64_t) * samples), "allocate rollout actions");
        check_cuda(cudaMalloc(&old_log_probabilities, sizeof(float) * samples), "allocate rollout log probabilities");
        check_cuda(cudaMalloc(&old_values, sizeof(float) * samples), "allocate rollout values");
        check_cuda(cudaMalloc(&rewards, sizeof(float) * samples), "allocate rollout rewards");
        check_cuda(cudaMalloc(&terminated, sizeof(std::uint8_t) * samples), "allocate rollout terminal flags");
        check_cuda(cudaMalloc(&truncated, sizeof(std::uint8_t) * samples), "allocate rollout truncation flags");
        check_cuda(cudaMalloc(&next_values, sizeof(float) * samples), "allocate rollout next values");
        check_cuda(cudaMalloc(&advantages, sizeof(float) * samples), "allocate rollout advantages");
        check_cuda(cudaMalloc(&returns, sizeof(float) * samples), "allocate rollout returns");
        check_cuda(cudaMalloc(&feature_tables, sizeof(std::int32_t) * samples), "allocate rollout feature tables");
        check_cuda(cudaMalloc(&entropies, sizeof(float) * samples), "allocate rollout entropies");
        entropy_recorded.assign(rollout_horizon, 0);
        check_cuda(cudaMemset(feature_tables, 0, sizeof(std::int32_t) * samples), "clear rollout feature tables");
        check_cuda(cudaMalloc(&advantage_statistics, sizeof(double) * 2), "allocate advantage statistics");
        check_cuda(cudaMalloc(&advantage_block_sums, sizeof(double) * advantage_reduction_blocks),
                   "allocate advantage block sums");
        check_cuda(cudaMalloc(&advantage_block_square_sums, sizeof(double) * advantage_reduction_blocks),
                   "allocate advantage block square sums");
        check_cuda(cudaMalloc(&discounted_returns, sizeof(float) * environments),
                   "allocate running discounted returns");
        check_cuda(cudaMemset(discounted_returns, 0, sizeof(float) * environments),
                   "zero running discounted returns");
        check_cuda(cudaMalloc(&return_samples, sizeof(float) * samples),
                   "allocate discounted return samples");
        } catch (...) {
            release();
            throw;
        }
    }

    void release() noexcept {
        cudaFree(return_samples);
        cudaFree(discounted_returns);
        cudaFree(advantage_block_square_sums);
        cudaFree(advantage_block_sums);
        cudaFree(advantage_statistics);
        cudaFree(returns);
        cudaFree(feature_tables);
        cudaFree(entropies);
        cudaFree(advantages);
        cudaFree(next_values);
        cudaFree(truncated);
        cudaFree(terminated);
        cudaFree(rewards);
        cudaFree(old_values);
        cudaFree(old_log_probabilities);
        cudaFree(actions);
        cudaFree(action_masks);
        cudaFree(observations);
    }

    ~Impl() { release(); }
};

GpuRolloutBuffer::GpuRolloutBuffer(
    std::size_t environment_count,
    std::size_t horizon,
    ActorCriticConfig config)
    : impl_(std::make_unique<Impl>(environment_count, horizon, config)) {}

GpuRolloutBuffer::~GpuRolloutBuffer() = default;
GpuRolloutBuffer::GpuRolloutBuffer(GpuRolloutBuffer&&) noexcept = default;
GpuRolloutBuffer& GpuRolloutBuffer::operator=(GpuRolloutBuffer&&) noexcept = default;

std::size_t GpuRolloutBuffer::environment_count() const noexcept { return impl_->environments; }
std::size_t GpuRolloutBuffer::horizon() const noexcept { return impl_->rollout_horizon; }
std::size_t GpuRolloutBuffer::sample_count() const noexcept { return impl_->samples; }

GpuRolloutView GpuRolloutBuffer::device_view() const noexcept {
    return {impl_->observations, impl_->action_masks, impl_->actions,
            impl_->old_log_probabilities, impl_->old_values, impl_->rewards,
            impl_->terminated, impl_->truncated, impl_->next_values,
            impl_->advantages, impl_->returns,
            impl_->environments, impl_->rollout_horizon, impl_->samples, impl_->feature_tables,
            std::all_of(impl_->entropy_recorded.begin(), impl_->entropy_recorded.end(),
                        [](std::uint8_t recorded) { return recorded != 0; }) ? impl_->entropies : nullptr};
}

void GpuRolloutBuffer::record_policy_device(
    std::size_t step,
    const float* observations,
    const std::uint8_t* action_masks,
    const std::int64_t* actions,
    const float* log_probabilities,
    const float* values,
    void* stream,
    const std::int32_t* feature_tables,
    const float* entropies) {
    if (step >= impl_->rollout_horizon) throw std::out_of_range("rollout step exceeds horizon");
    if (!observations || !action_masks || !actions || !log_probabilities || !values) {
        throw std::invalid_argument("rollout device pointers cannot be null");
    }
    const auto cuda_stream = as_stream(stream);
    const std::size_t sample_offset = step * impl_->environments;
    impl_->entropy_recorded[step] = entropies != nullptr;
    if (entropies != nullptr) {
        check_cuda(cudaMemcpyAsync(impl_->entropies + sample_offset, entropies, sizeof(float) * impl_->environments,
                                   cudaMemcpyDeviceToDevice, cuda_stream), "record rollout entropies");
    }
    if (feature_tables != nullptr) {
        check_cuda(cudaMemcpyAsync(impl_->feature_tables + sample_offset, feature_tables,
                                   sizeof(std::int32_t) * impl_->environments, cudaMemcpyDeviceToDevice, cuda_stream),
                   "record rollout feature tables");
    } else {
        check_cuda(cudaMemsetAsync(impl_->feature_tables + sample_offset, 0, sizeof(std::int32_t) * impl_->environments,
                                   cuda_stream), "clear rollout feature tables");
    }
    check_cuda(cudaMemcpyAsync(
        impl_->observations + sample_offset * impl_->config.observation_size,
        observations, sizeof(float) * impl_->environments * impl_->config.observation_size,
        cudaMemcpyDeviceToDevice, cuda_stream), "record rollout observations");
    check_cuda(cudaMemcpyAsync(
        impl_->action_masks + sample_offset * impl_->config.action_count,
        action_masks, sizeof(std::uint8_t) * impl_->environments * impl_->config.action_count,
        cudaMemcpyDeviceToDevice, cuda_stream), "record rollout action masks");
    check_cuda(cudaMemcpyAsync(impl_->actions + sample_offset, actions,
                               sizeof(std::int64_t) * impl_->environments,
                               cudaMemcpyDeviceToDevice, cuda_stream), "record rollout actions");
    check_cuda(cudaMemcpyAsync(impl_->old_log_probabilities + sample_offset, log_probabilities,
                               sizeof(float) * impl_->environments,
                               cudaMemcpyDeviceToDevice, cuda_stream), "record rollout log probabilities");
    check_cuda(cudaMemcpyAsync(impl_->old_values + sample_offset, values,
                               sizeof(float) * impl_->environments,
                               cudaMemcpyDeviceToDevice, cuda_stream), "record rollout values");
}

void GpuRolloutBuffer::record_outcome_device(
    std::size_t step,
    const float* rewards,
    const std::uint8_t* terminated,
    const std::uint8_t* truncated,
    const float* next_values,
    float reward_scale,
    void* stream) {
    if (step >= impl_->rollout_horizon) throw std::out_of_range("rollout step exceeds horizon");
    if (!rewards || !terminated || !truncated || !next_values) {
        throw std::invalid_argument("outcome device pointers cannot be null");
    }
    if (!std::isfinite(reward_scale) || reward_scale <= 0.0F) {
        throw std::invalid_argument("reward scale must be finite and positive");
    }
    const auto cuda_stream = as_stream(stream);
    const std::size_t sample_offset = step * impl_->environments;
    record_outcome_kernel<<<blocks_for(impl_->environments), kThreads, 0, cuda_stream>>>(
        impl_->rewards + sample_offset, impl_->terminated + sample_offset,
        impl_->truncated + sample_offset, impl_->next_values + sample_offset,
        rewards, terminated, truncated, next_values, reward_scale, impl_->environments);
    check_cuda(cudaGetLastError(), "launch rollout outcome recording kernel");
}

void GpuRolloutBuffer::compute_gae(
    float gamma,
    float gae_lambda,
    bool normalize,
    void* stream) {
    if (!std::isfinite(gamma) || !std::isfinite(gae_lambda) ||
        !(gamma >= 0.0F && gamma <= 1.0F && gae_lambda >= 0.0F && gae_lambda <= 1.0F)) {
        throw std::invalid_argument("gamma and gae_lambda must be in [0, 1]");
    }
    const auto cuda_stream = as_stream(stream);
    gae_kernel<<<blocks_for(impl_->environments), kThreads, 0, cuda_stream>>>(
        impl_->rewards, impl_->old_values, impl_->terminated, impl_->truncated, impl_->next_values,
        impl_->environments, impl_->rollout_horizon, gamma, gae_lambda,
        impl_->advantages, impl_->returns);
    if (normalize) {
        advantage_stats_kernel<<<impl_->advantage_reduction_blocks, kThreads, 0, cuda_stream>>>(
            impl_->advantages, impl_->samples,
            impl_->advantage_block_sums, impl_->advantage_block_square_sums);
        finalize_advantage_stats_kernel<<<1, 1, 0, cuda_stream>>>(
            impl_->advantage_block_sums, impl_->advantage_block_square_sums,
            impl_->advantage_reduction_blocks, impl_->advantage_statistics);
        normalize_advantages_kernel<<<blocks_for(impl_->samples), kThreads, 0, cuda_stream>>>(
            impl_->advantages, impl_->samples, impl_->advantage_statistics);
    }
    check_cuda(cudaGetLastError(), "launch rollout GAE kernels");
}

float GpuRolloutBuffer::normalize_rewards(float gamma, float clip, void* stream) {
    if (!std::isfinite(gamma) || gamma < 0.0F || gamma > 1.0F) {
        throw std::invalid_argument("return normalization gamma must be in [0, 1]");
    }
    if (!std::isfinite(clip) || clip <= 0.0F) {
        throw std::invalid_argument("return normalization clip must be finite and positive");
    }
    const auto cuda_stream = as_stream(stream);
    discounted_return_kernel<<<blocks_for(impl_->environments), kThreads, 0, cuda_stream>>>(
        impl_->rewards, impl_->terminated, impl_->truncated,
        impl_->environments, impl_->rollout_horizon, gamma,
        impl_->discounted_returns, impl_->return_samples);
    advantage_stats_kernel<<<impl_->advantage_reduction_blocks, kThreads, 0, cuda_stream>>>(
        impl_->return_samples, impl_->samples,
        impl_->advantage_block_sums, impl_->advantage_block_square_sums);
    finalize_advantage_stats_kernel<<<1, 1, 0, cuda_stream>>>(
        impl_->advantage_block_sums, impl_->advantage_block_square_sums,
        impl_->advantage_reduction_blocks, impl_->advantage_statistics);
    check_cuda(cudaGetLastError(), "launch return normalization statistics");
    std::array<double, 2> sums{};
    check_cuda(cudaMemcpyAsync(sums.data(), impl_->advantage_statistics, sizeof(double) * 2,
                               cudaMemcpyDeviceToHost, cuda_stream), "download return statistics");
    check_cuda(cudaStreamSynchronize(cuda_stream), "synchronize return statistics");
    const double batch_count = static_cast<double>(impl_->samples);
    const double batch_mean = sums[0] / batch_count;
    const double batch_m2 = std::max(0.0, sums[1] - sums[0] * batch_mean);
    if (!std::isfinite(batch_mean) || !std::isfinite(batch_m2)) {
        throw std::runtime_error("discounted returns became non-finite during return normalization");
    }
    const double running_count = static_cast<double>(impl_->return_count);
    const double total = running_count + batch_count;
    const double delta = batch_mean - impl_->return_mean;
    impl_->return_variance = (impl_->return_variance * running_count + batch_m2 +
                              delta * delta * running_count * batch_count / total) / total;
    impl_->return_mean += delta * batch_count / total;
    impl_->return_count += impl_->samples;
    const float standard_deviation = static_cast<float>(std::sqrt(impl_->return_variance + 1e-8));
    scale_rewards_kernel<<<blocks_for(impl_->samples), kThreads, 0, cuda_stream>>>(
        impl_->rewards, impl_->samples, 1.0F / standard_deviation, clip);
    check_cuda(cudaGetLastError(), "launch reward normalization");
    return standard_deviation;
}

double GpuRolloutBuffer::mean_reward(void* stream) {
    const auto cuda_stream = as_stream(stream);
    advantage_stats_kernel<<<impl_->advantage_reduction_blocks, kThreads, 0, cuda_stream>>>(
        impl_->rewards, impl_->samples,
        impl_->advantage_block_sums, impl_->advantage_block_square_sums);
    finalize_advantage_stats_kernel<<<1, 1, 0, cuda_stream>>>(
        impl_->advantage_block_sums, impl_->advantage_block_square_sums,
        impl_->advantage_reduction_blocks, impl_->advantage_statistics);
    check_cuda(cudaGetLastError(), "launch reward statistics");
    std::array<double, 2> sums{};
    check_cuda(cudaMemcpyAsync(sums.data(), impl_->advantage_statistics, sizeof(double) * 2,
                               cudaMemcpyDeviceToHost, cuda_stream), "download reward statistics");
    check_cuda(cudaStreamSynchronize(cuda_stream), "synchronize reward statistics");
    return sums[0] / static_cast<double>(impl_->samples);
}

ReturnNormalizerState GpuRolloutBuffer::return_normalizer_state(void* stream) const {
    return {impl_->return_count, impl_->return_mean, impl_->return_variance,
            download(impl_->discounted_returns, impl_->environments, as_stream(stream),
                     "download running discounted returns")};
}

void GpuRolloutBuffer::restore_return_normalizer_state(
    const ReturnNormalizerState& state,
    void* stream) {
    if (state.discounted_returns.size() != impl_->environments ||
        !std::isfinite(state.mean) || !std::isfinite(state.variance) || state.variance < 0.0 ||
        !std::all_of(state.discounted_returns.begin(), state.discounted_returns.end(),
                     [](float value) { return std::isfinite(value); })) {
        throw std::invalid_argument("return normalizer state is invalid for this rollout buffer");
    }
    const auto cuda_stream = as_stream(stream);
    check_cuda(cudaMemcpyAsync(impl_->discounted_returns, state.discounted_returns.data(),
                               sizeof(float) * impl_->environments, cudaMemcpyHostToDevice, cuda_stream),
               "upload running discounted returns");
    check_cuda(cudaStreamSynchronize(cuda_stream), "synchronize return normalizer restore");
    impl_->return_count = state.count;
    impl_->return_mean = state.mean;
    impl_->return_variance = state.variance;
}

void GpuRolloutBuffer::synchronize(void* stream) const {
    check_cuda(cudaStreamSynchronize(as_stream(stream)), "synchronize rollout buffer");
}

std::vector<float> GpuRolloutBuffer::download_advantages(void* stream) const {
    return download(impl_->advantages, impl_->samples, as_stream(stream), "download advantages");
}

std::vector<float> GpuRolloutBuffer::download_returns(void* stream) const {
    return download(impl_->returns, impl_->samples, as_stream(stream), "download returns");
}

std::vector<float> GpuRolloutBuffer::download_rewards(void* stream) const {
    return download(impl_->rewards, impl_->samples, as_stream(stream), "download rollout rewards");
}

std::vector<float> GpuRolloutBuffer::download_values(void* stream) const {
    return download(impl_->old_values, impl_->samples, as_stream(stream), "download rollout values");
}

std::vector<std::uint8_t> GpuRolloutBuffer::download_terminated(void* stream) const {
    return download(impl_->terminated, impl_->samples, as_stream(stream), "download rollout terminal flags");
}

std::vector<std::uint8_t> GpuRolloutBuffer::download_truncated(void* stream) const {
    return download(impl_->truncated, impl_->samples, as_stream(stream), "download rollout truncation flags");
}

std::vector<float> GpuRolloutBuffer::download_next_values(void* stream) const {
    return download(impl_->next_values, impl_->samples, as_stream(stream), "download rollout next values");
}

}  // namespace t8::v2
