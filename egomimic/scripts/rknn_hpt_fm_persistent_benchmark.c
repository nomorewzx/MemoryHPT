#define _POSIX_C_SOURCE 200809L

#include "rknn_api.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ACTION_ELEMS (100u * 6u)
#define CONDITION_ELEMS (64u * 256u)

static void fail(const char* operation, int status) {
  fprintf(stderr, "error: %s failed: %d\n", operation, status);
  exit(1);
}

static void checked(const char* operation, int status) {
  if (status != RKNN_SUCC) fail(operation, status);
}

static float* read_floats(const char* path, size_t expected) {
  FILE* file = fopen(path, "rb");
  float* values;
  long bytes;
  if (file == NULL) {
    fprintf(stderr, "error: cannot open %s\n", path);
    exit(1);
  }
  fseek(file, 0, SEEK_END);
  bytes = ftell(file);
  fseek(file, 0, SEEK_SET);
  if (bytes != (long)(expected * sizeof(float))) {
    fprintf(stderr, "error: %s has %ld bytes, expected %zu\n", path, bytes,
            expected * sizeof(float));
    exit(1);
  }
  values = (float*)malloc(expected * sizeof(float));
  if (values == NULL || fread(values, sizeof(float), expected, file) != expected) {
    fprintf(stderr, "error: cannot read %s\n", path);
    exit(1);
  }
  fclose(file);
  return values;
}

static void write_floats(const char* path, const float* values, size_t count) {
  FILE* file = fopen(path, "wb");
  if (file == NULL || fwrite(values, sizeof(float), count, file) != count) {
    fprintf(stderr, "error: cannot write %s\n", path);
    exit(1);
  }
  fclose(file);
}

static double now_ms(void) {
  struct timespec value;
  clock_gettime(CLOCK_MONOTONIC, &value);
  return (double)value.tv_sec * 1000.0 + (double)value.tv_nsec / 1000000.0;
}

static int compare_double(const void* lhs, const void* rhs) {
  const double a = *(const double*)lhs;
  const double b = *(const double*)rhs;
  return (a > b) - (a < b);
}

static double percentile(const double* samples, size_t count, double fraction) {
  double* ordered = (double*)malloc(count * sizeof(double));
  size_t index;
  memcpy(ordered, samples, count * sizeof(double));
  qsort(ordered, count, sizeof(double), compare_double);
  index = (size_t)ceil(fraction * (double)count);
  if (index == 0) index = 1;
  if (index > count) index = count;
  {
    const double result = ordered[index - 1];
    free(ordered);
    return result;
  }
}

typedef struct Runtime {
  rknn_context context;
  rknn_input_output_num count;
  rknn_tensor_attr* inputs;
  rknn_tensor_attr* outputs;
  int action_index;
  int timestep_index;
  int condition_index;
} Runtime;

static int find_input(const Runtime* runtime, const char* name) {
  uint32_t i;
  for (i = 0; i < runtime->count.n_input; ++i) {
    if (strcmp(runtime->inputs[i].name, name) == 0) return (int)i;
  }
  fprintf(stderr, "error: model has no input named %s\n", name);
  exit(1);
}

static Runtime create_runtime(const char* model_path) {
  Runtime runtime;
  rknn_sdk_version version;
  uint32_t i;
  memset(&runtime, 0, sizeof(runtime));
  checked("rknn_init",
          rknn_init(&runtime.context, (void*)model_path, 0, 0, NULL));
  checked("rknn_set_core_mask",
          rknn_set_core_mask(runtime.context, RKNN_NPU_CORE_0_1_2));
  memset(&version, 0, sizeof(version));
  checked("RKNN_QUERY_SDK_VERSION",
          rknn_query(runtime.context, RKNN_QUERY_SDK_VERSION, &version,
                     sizeof(version)));
  fprintf(stderr, "runtime=%s driver=%s\n", version.api_version,
          version.drv_version);
  checked("RKNN_QUERY_IN_OUT_NUM",
          rknn_query(runtime.context, RKNN_QUERY_IN_OUT_NUM, &runtime.count,
                     sizeof(runtime.count)));
  runtime.inputs =
      (rknn_tensor_attr*)calloc(runtime.count.n_input, sizeof(rknn_tensor_attr));
  runtime.outputs = (rknn_tensor_attr*)calloc(runtime.count.n_output,
                                               sizeof(rknn_tensor_attr));
  for (i = 0; i < runtime.count.n_input; ++i) {
    runtime.inputs[i].index = i;
    checked("RKNN_QUERY_INPUT_ATTR",
            rknn_query(runtime.context, RKNN_QUERY_INPUT_ATTR,
                       &runtime.inputs[i], sizeof(runtime.inputs[i])));
    fprintf(stderr, "input[%u]=%s elems=%u type=%d fmt=%d\n", i,
            runtime.inputs[i].name, runtime.inputs[i].n_elems,
            runtime.inputs[i].type, runtime.inputs[i].fmt);
  }
  for (i = 0; i < runtime.count.n_output; ++i) {
    runtime.outputs[i].index = i;
    checked("RKNN_QUERY_OUTPUT_ATTR",
            rknn_query(runtime.context, RKNN_QUERY_OUTPUT_ATTR,
                       &runtime.outputs[i], sizeof(runtime.outputs[i])));
    fprintf(stderr, "output[%u]=%s elems=%u type=%d fmt=%d\n", i,
            runtime.outputs[i].name, runtime.outputs[i].n_elems,
            runtime.outputs[i].type, runtime.outputs[i].fmt);
  }
  runtime.action_index = find_input(&runtime, "noisy_action");
  runtime.timestep_index = find_input(&runtime, "timestep");
  runtime.condition_index = find_input(&runtime, "condition");
  return runtime;
}

static void destroy_runtime(Runtime* runtime) {
  free(runtime->inputs);
  free(runtime->outputs);
  rknn_destroy(runtime->context);
}

static void fill_input(rknn_input* input, const rknn_tensor_attr* attr,
                       void* data, uint32_t bytes) {
  memset(input, 0, sizeof(*input));
  input->index = attr->index;
  input->buf = data;
  input->size = bytes;
  input->pass_through = 0;
  input->type = RKNN_TENSOR_FLOAT32;
  input->fmt = attr->fmt;
}

static void standard_step(Runtime* runtime, float* action, float timestep,
                          const float* condition, float* velocity) {
  rknn_input* inputs =
      (rknn_input*)calloc(runtime->count.n_input, sizeof(rknn_input));
  rknn_output output;
  fill_input(&inputs[runtime->action_index],
             &runtime->inputs[runtime->action_index], action,
             ACTION_ELEMS * sizeof(float));
  fill_input(&inputs[runtime->timestep_index],
             &runtime->inputs[runtime->timestep_index], &timestep,
             sizeof(float));
  fill_input(&inputs[runtime->condition_index],
             &runtime->inputs[runtime->condition_index], (void*)condition,
             CONDITION_ELEMS * sizeof(float));
  checked("rknn_inputs_set",
          rknn_inputs_set(runtime->context, runtime->count.n_input, inputs));
  free(inputs);
  checked("rknn_run", rknn_run(runtime->context, NULL));
  memset(&output, 0, sizeof(output));
  output.index = 0;
  output.want_float = 1;
  output.is_prealloc = 1;
  output.buf = velocity;
  output.size = ACTION_ELEMS * sizeof(float);
  checked("rknn_outputs_get",
          rknn_outputs_get(runtime->context, 1, &output, NULL));
  checked("rknn_outputs_release",
          rknn_outputs_release(runtime->context, 1, &output));
}

typedef struct PersistentBuffers {
  rknn_tensor_mem** inputs;
  rknn_tensor_mem* output;
} PersistentBuffers;

static PersistentBuffers create_persistent(Runtime* runtime,
                                            const float* condition) {
  PersistentBuffers buffers;
  uint32_t i;
  buffers.inputs = (rknn_tensor_mem**)calloc(runtime->count.n_input,
                                              sizeof(rknn_tensor_mem*));
  buffers.output = NULL;
  for (i = 0; i < runtime->count.n_input; ++i) {
    rknn_tensor_attr attr = runtime->inputs[i];
    attr.type = RKNN_TENSOR_FLOAT32;
    attr.pass_through = 0;
    buffers.inputs[i] =
        rknn_create_mem(runtime->context, attr.n_elems * sizeof(float));
    if (buffers.inputs[i] == NULL) fail("rknn_create_mem(input)", -1);
    checked("rknn_set_io_mem(input)",
            rknn_set_io_mem(runtime->context, buffers.inputs[i], &attr));
  }
  {
    rknn_tensor_attr attr = runtime->outputs[0];
    attr.type = RKNN_TENSOR_FLOAT32;
    attr.pass_through = 0;
    buffers.output =
        rknn_create_mem(runtime->context, attr.n_elems * sizeof(float));
    if (buffers.output == NULL) fail("rknn_create_mem(output)", -1);
    checked("rknn_set_io_mem(output)",
            rknn_set_io_mem(runtime->context, buffers.output, &attr));
  }
  memcpy(buffers.inputs[runtime->condition_index]->virt_addr, condition,
         CONDITION_ELEMS * sizeof(float));
  return buffers;
}

static void destroy_persistent(Runtime* runtime, PersistentBuffers* buffers) {
  uint32_t i;
  for (i = 0; i < runtime->count.n_input; ++i) {
    rknn_destroy_mem(runtime->context, buffers->inputs[i]);
  }
  rknn_destroy_mem(runtime->context, buffers->output);
  free(buffers->inputs);
}

static void persistent_step(Runtime* runtime, PersistentBuffers* buffers,
                            float timestep) {
  memcpy(buffers->inputs[runtime->timestep_index]->virt_addr, &timestep,
         sizeof(float));
  /* With the default rknn_init flags, rknn_run flushes bound input caches and
   * invalidates bound output caches. Explicit rknn_mem_sync calls duplicate
   * that work and made the persistent path slower in the first benchmark. */
  checked("rknn_run", rknn_run(runtime->context, NULL));
}

int main(int argc, char** argv) {
  const char* model_path;
  const char* mode;
  const char* output_path;
  int steps;
  int warmup;
  int iterations;
  int query;
  float* initial_action;
  float* condition;
  float* final_action;
  float* velocity;
  double* samples;
  Runtime runtime;
  PersistentBuffers persistent;
  int use_persistent;

  if (argc != 9) {
    fprintf(stderr,
            "usage: %s MODEL NOISE.bin CONDITION.bin standard|persistent "
            "STEPS WARMUP ITERS OUTPUT.bin\n",
            argv[0]);
    return 2;
  }
  model_path = argv[1];
  mode = argv[4];
  steps = atoi(argv[5]);
  warmup = atoi(argv[6]);
  iterations = atoi(argv[7]);
  output_path = argv[8];
  if (steps <= 0 || warmup < 0 || iterations <= 0) {
    fprintf(stderr, "error: invalid iteration count\n");
    return 1;
  }
  use_persistent = strcmp(mode, "persistent") == 0;
  if (!use_persistent && strcmp(mode, "standard") != 0) {
    fprintf(stderr, "error: mode must be standard or persistent\n");
    return 1;
  }

  initial_action = read_floats(argv[2], ACTION_ELEMS);
  condition = read_floats(argv[3], CONDITION_ELEMS);
  final_action = (float*)malloc(ACTION_ELEMS * sizeof(float));
  velocity = (float*)malloc(ACTION_ELEMS * sizeof(float));
  samples = (double*)malloc(iterations * sizeof(double));
  runtime = create_runtime(model_path);
  memset(&persistent, 0, sizeof(persistent));
  if (use_persistent) persistent = create_persistent(&runtime, condition);

  for (query = -warmup; query < iterations; ++query) {
    float* action;
    float timestep = 1.0f;
    const float dt = -1.0f / (float)steps;
    int step;
    double started;
    if (use_persistent) {
      action = (float*)persistent.inputs[runtime.action_index]->virt_addr;
    } else {
      action = final_action;
    }
    memcpy(action, initial_action, ACTION_ELEMS * sizeof(float));
    started = now_ms();
    for (step = 0; step < steps; ++step) {
      size_t i;
      const float* current_velocity;
      if (use_persistent) {
        persistent_step(&runtime, &persistent, timestep);
        current_velocity = (const float*)persistent.output->virt_addr;
      } else {
        standard_step(&runtime, action, timestep, condition, velocity);
        current_velocity = velocity;
      }
      for (i = 0; i < ACTION_ELEMS; ++i) {
        action[i] += dt * current_velocity[i];
      }
      timestep += dt;
    }
    if (query >= 0) samples[query] = now_ms() - started;
    memcpy(final_action, action, ACTION_ELEMS * sizeof(float));
  }

  write_floats(output_path, final_action, ACTION_ELEMS);
  {
    double sum = 0.0;
    double minimum = samples[0];
    double maximum = samples[0];
    double checksum = 0.0;
    float output_min = final_action[0];
    float output_max = final_action[0];
    int finite = 1;
    int i;
    for (i = 0; i < iterations; ++i) {
      sum += samples[i];
      if (samples[i] < minimum) minimum = samples[i];
      if (samples[i] > maximum) maximum = samples[i];
    }
    for (i = 0; i < (int)ACTION_ELEMS; ++i) {
      checksum += final_action[i];
      if (final_action[i] < output_min) output_min = final_action[i];
      if (final_action[i] > output_max) output_max = final_action[i];
      finite = finite && isfinite(final_action[i]);
    }
    printf("{\n");
    printf("  \"mode\": \"%s\",\n", mode);
    printf("  \"steps\": %d,\n", steps);
    printf("  \"warmup\": %d,\n", warmup);
    printf("  \"iterations\": %d,\n", iterations);
    printf("  \"latency_ms\": {\"mean\": %.6f, \"p50\": %.6f, "
           "\"p90\": %.6f, \"min\": %.6f, \"max\": %.6f},\n",
           sum / iterations, percentile(samples, iterations, 0.5),
           percentile(samples, iterations, 0.9), minimum, maximum);
    printf("  \"output\": {\"finite\": %s, \"min\": %.9g, "
           "\"max\": %.9g, \"checksum\": %.12g}\n",
           finite ? "true" : "false", output_min, output_max, checksum);
    printf("}\n");
  }

  if (use_persistent) destroy_persistent(&runtime, &persistent);
  destroy_runtime(&runtime);
  free(samples);
  free(velocity);
  free(final_action);
  free(condition);
  free(initial_action);
  return 0;
}
