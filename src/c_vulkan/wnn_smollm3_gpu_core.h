#ifndef WNN_SMOLLM3_GPU_CORE_H
#define WNN_SMOLLM3_GPU_CORE_H

/*
 * Shared Full-On-GPU Vulkan Compute Core for SmolLM3-3B WNN
 * ==========================================================
 * Keeps 100% of KV Cache (4-bit packed TurboQuant + FP32 scales), RoPE,
 * Split-KV FlashAttention (Full & CBA L24-33), RMSNorm, SwiGLU, and Residuals
 * resident in DEVICE_LOCAL VRAM and executes all 36 layers + LM head inside
 * ONE vkQueueSubmit per forward batch (batch_k = 1..8).
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <io.h>
  #include <immintrin.h>
  #define WNN_ACCESS _access
#else
  #include <dlfcn.h>
  #include <dirent.h>
  #include <unistd.h>
  #include <immintrin.h>
  #define WNN_ACCESS access
#endif

#if !defined(FORCE_PORTABLE_VK_DEFS) && defined(__has_include)
  #if __has_include(<vulkan/vulkan.h>)
    #include <vulkan/vulkan.h>
    #define WNN_HAS_SYSTEM_VULKAN_H 1
  #endif
#endif

#ifndef WNN_HAS_SYSTEM_VULKAN_H
  #ifdef _WIN32
    #define VKAPI_CALL __stdcall
    #define VKAPI_PTR  __stdcall
  #else
    #define VKAPI_CALL
    #define VKAPI_PTR
  #endif
  #define VK_MAKE_VERSION(major, minor, patch) ((((uint32_t)(major)) << 22) | (((uint32_t)(minor)) << 12) | ((uint32_t)(patch)))
  #define VK_API_VERSION_1_2 VK_MAKE_VERSION(1, 2, 0)
  #define VK_NULL_HANDLE 0
  #define VK_WHOLE_SIZE (~0ULL)
  #define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256
  #define VK_UUID_SIZE 16
  #define VK_MAX_MEMORY_TYPES 32
  #define VK_MAX_MEMORY_HEAPS 16
  typedef uint32_t VkFlags;
  typedef uint32_t VkBool32;
  typedef uint64_t VkDeviceSize;
  typedef struct VkInstance_T* VkInstance;
  typedef struct VkPhysicalDevice_T* VkPhysicalDevice;
  typedef struct VkDevice_T* VkDevice;
  typedef struct VkQueue_T* VkQueue;
  typedef struct VkCommandPool_T* VkCommandPool;
  typedef struct VkCommandBuffer_T* VkCommandBuffer;
  typedef struct VkBuffer_T* VkBuffer;
  typedef struct VkDeviceMemory_T* VkDeviceMemory;
  typedef struct VkDescriptorSetLayout_T* VkDescriptorSetLayout;
  typedef struct VkPipelineLayout_T* VkPipelineLayout;
  typedef struct VkShaderModule_T* VkShaderModule;
  typedef struct VkPipeline_T* VkPipeline;
  typedef struct VkDescriptorPool_T* VkDescriptorPool;
  typedef struct VkDescriptorSet_T* VkDescriptorSet;
  typedef struct VkFence_T* VkFence;
  typedef struct VkPipelineCache_T* VkPipelineCache;
  typedef struct VkAllocationCallbacks VkAllocationCallbacks;
  typedef enum VkResult { VK_SUCCESS = 0, VK_NOT_READY = 1 } VkResult;
  typedef enum VkStructureType {
      VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
      VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
      VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
      VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
      VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
      VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6,
      VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
      VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
      VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
      VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
      VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
      VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
  } VkStructureType;
  typedef enum VkPhysicalDeviceType {
      VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
      VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
      VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
      VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
      VK_PHYSICAL_DEVICE_TYPE_CPU = 4,
  } VkPhysicalDeviceType;
  typedef enum VkSharingMode { VK_SHARING_MODE_EXCLUSIVE = 0 } VkSharingMode;
  typedef enum VkCommandBufferLevel { VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0 } VkCommandBufferLevel;
  typedef enum VkPipelineBindPoint { VK_PIPELINE_BIND_POINT_COMPUTE = 1 } VkPipelineBindPoint;
  typedef enum VkDescriptorType { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7 } VkDescriptorType;
  typedef enum VkShaderStageFlagBits { VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020 } VkShaderStageFlagBits;
  typedef enum VkQueueFlagBits { VK_QUEUE_COMPUTE_BIT = 0x00000002 } VkQueueFlagBits;
  typedef enum VkCommandPoolCreateFlagBits { VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002 } VkCommandPoolCreateFlagBits;
  typedef enum VkCommandBufferUsageFlagBits { VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001 } VkCommandBufferUsageFlagBits;
  typedef enum VkBufferUsageFlagBits {
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001,
      VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020
  } VkBufferUsageFlagBits;
  typedef enum VkMemoryPropertyFlagBits {
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002,
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004,
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x00000008,
  } VkMemoryPropertyFlagBits;
  typedef enum VkMemoryHeapFlagBits { VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x00000001 } VkMemoryHeapFlagBits;
  typedef enum VkAccessFlagBits {
      VK_ACCESS_SHADER_READ_BIT = 0x00000020,
      VK_ACCESS_SHADER_WRITE_BIT = 0x00000040,
      VK_ACCESS_TRANSFER_READ_BIT = 0x00000800,
      VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000,
  } VkAccessFlagBits;
  typedef enum VkPipelineStageFlagBits {
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800,
      VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000,
  } VkPipelineStageFlagBits;
  typedef VkFlags VkMemoryPropertyFlags; typedef VkFlags VkBufferUsageFlags; typedef VkFlags VkPipelineStageFlags;
  typedef VkFlags VkShaderStageFlags; typedef VkFlags VkQueueFlags; typedef VkFlags VkMemoryHeapFlags;
  typedef struct { uint32_t maxImageDimension1D, maxImageDimension2D, maxImageDimension3D, maxImageDimensionCube, maxImageArrayLayers, maxTexelBufferElements, maxUniformBufferRange, maxStorageBufferRange; uint8_t _pad[464]; uint64_t _align_u64_tail; } VkPhysicalDeviceLimits;
  typedef struct { uint32_t apiVersion, driverVersion, vendorID, deviceID; VkPhysicalDeviceType deviceType; char deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]; uint8_t pipelineCacheUUID[VK_UUID_SIZE]; VkPhysicalDeviceLimits limits; uint32_t sparse[5]; } VkPhysicalDeviceProperties;
  typedef struct { VkQueueFlags queueFlags; uint32_t queueCount, timestampValidBits; struct { uint32_t w, h, d; } minImageTransferGranularity; } VkQueueFamilyProperties;
  typedef struct { VkMemoryPropertyFlags propertyFlags; uint32_t heapIndex; } VkMemoryType;
  typedef struct { VkDeviceSize size; VkMemoryHeapFlags flags; } VkMemoryHeap;
  typedef struct { uint32_t memoryTypeCount; VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES]; uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS]; } VkPhysicalDeviceMemoryProperties;
  typedef struct { VkDeviceSize size, alignment; uint32_t memoryTypeBits; } VkMemoryRequirements;
  typedef struct { VkStructureType sType; const void* pNext; const char* pApplicationName; uint32_t applicationVersion; const char* pEngineName; uint32_t engineVersion; uint32_t apiVersion; } VkApplicationInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; const VkApplicationInfo* pApplicationInfo; uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames; uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames; } VkInstanceCreateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex, queueCount; const float* pQueuePriorities; } VkDeviceQueueCreateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo* pQueueCreateInfos; uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames; uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames; const void* pEnabledFeatures; } VkDeviceCreateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; VkDeviceSize size; VkBufferUsageFlags usage; VkSharingMode sharingMode; uint32_t queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices; } VkBufferCreateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkDeviceSize allocationSize; uint32_t memoryTypeIndex; } VkMemoryAllocateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkDeviceMemory memory; VkDeviceSize offset, size; } VkMappedMemoryRange;
  typedef struct { VkDeviceSize srcOffset, dstOffset, size; } VkBufferCopy;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags srcAccessMask; VkFlags dstAccessMask; } VkMemoryBarrier;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex; } VkCommandPoolCreateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkCommandPool commandPool; VkCommandBufferLevel level; uint32_t commandBufferCount; } VkCommandBufferAllocateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; const void* pInheritanceInfo; } VkCommandBufferBeginInfo;
  typedef struct { VkStructureType sType; const void* pNext; uint32_t waitSemaphoreCount; const void* pWaitSemaphores; const VkPipelineStageFlags* pWaitDstStageMask; uint32_t commandBufferCount; const VkCommandBuffer* pCommandBuffers; uint32_t signalSemaphoreCount; const void* pSignalSemaphores; } VkSubmitInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; } VkFenceCreateInfo;
  typedef struct { uint32_t binding; VkDescriptorType descriptorType; uint32_t descriptorCount; VkShaderStageFlags stageFlags; const void* pImmutableSamplers; } VkDescriptorSetLayoutBinding;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t bindingCount; const VkDescriptorSetLayoutBinding* pBindings; } VkDescriptorSetLayoutCreateInfo;
  typedef struct { VkShaderStageFlags stageFlags; uint32_t offset, size; } VkPushConstantRange;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts; uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges; } VkPipelineLayoutCreateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; size_t codeSize; const uint32_t* pCode; } VkShaderModuleCreateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; VkShaderStageFlagBits stage; VkShaderModule module; const char* pName; const void* pSpecializationInfo; } VkPipelineShaderStageCreateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout; VkPipeline basePipelineHandle; int32_t basePipelineIndex; } VkComputePipelineCreateInfo;
  typedef struct { VkDescriptorType type; uint32_t descriptorCount; } VkDescriptorPoolSize;
  typedef struct { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t maxSets, poolSizeCount; const VkDescriptorPoolSize* pPoolSizes; } VkDescriptorPoolCreateInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkDescriptorPool descriptorPool; uint32_t descriptorSetCount; const VkDescriptorSetLayout* pSetLayouts; } VkDescriptorSetAllocateInfo;
  typedef struct { VkBuffer buffer; VkDeviceSize offset, range; } VkDescriptorBufferInfo;
  typedef struct { VkStructureType sType; const void* pNext; VkDescriptorSet dstSet; uint32_t dstBinding, dstArrayElement, descriptorCount; VkDescriptorType descriptorType; const void* pImageInfo; const VkDescriptorBufferInfo* pBufferInfo; const void* pTexelBufferView; } VkWriteDescriptorSet;
  typedef VkResult (VKAPI_PTR *PFN_vkCreateInstance)(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyInstance)(VkInstance, const VkAllocationCallbacks*);
  typedef VkResult (VKAPI_PTR *PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
  typedef void     (VKAPI_PTR *PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
  typedef void     (VKAPI_PTR *PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
  typedef void     (VKAPI_PTR *PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
  typedef VkResult (VKAPI_PTR *PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyDevice)(VkDevice, const VkAllocationCallbacks*);
  typedef void     (VKAPI_PTR *PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
  typedef VkResult (VKAPI_PTR *PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const VkAllocationCallbacks*);
  typedef void     (VKAPI_PTR *PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
  typedef VkResult (VKAPI_PTR *PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory*);
  typedef void     (VKAPI_PTR *PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*);
  typedef VkResult (VKAPI_PTR *PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
  typedef VkResult (VKAPI_PTR *PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
  typedef void     (VKAPI_PTR *PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
  typedef VkResult (VKAPI_PTR *PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const VkAllocationCallbacks*);
  typedef VkResult (VKAPI_PTR *PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*, VkDescriptorSetLayout*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*);
  typedef VkResult (VKAPI_PTR *PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*);
  typedef VkResult (VKAPI_PTR *PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const VkAllocationCallbacks*);
  typedef VkResult (VKAPI_PTR *PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const VkAllocationCallbacks*, VkDescriptorPool*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const VkAllocationCallbacks*);
  typedef VkResult (VKAPI_PTR *PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
  typedef void     (VKAPI_PTR *PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
  typedef VkResult (VKAPI_PTR *PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const VkAllocationCallbacks*);
  typedef VkResult (VKAPI_PTR *PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
  typedef void     (VKAPI_PTR *PFN_vkFreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*);
  typedef VkResult (VKAPI_PTR *PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
  typedef VkResult (VKAPI_PTR *PFN_vkEndCommandBuffer)(VkCommandBuffer);
  typedef void     (VKAPI_PTR *PFN_vkCmdBindPipeline)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
  typedef void     (VKAPI_PTR *PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
  typedef void     (VKAPI_PTR *PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t, const void*);
  typedef void     (VKAPI_PTR *PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
  typedef void     (VKAPI_PTR *PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
  typedef void     (VKAPI_PTR *PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*);
  typedef VkResult (VKAPI_PTR *PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
  typedef VkResult (VKAPI_PTR *PFN_vkQueueWaitIdle)(VkQueue);
  typedef VkResult (VKAPI_PTR *PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence*);
  typedef void     (VKAPI_PTR *PFN_vkDestroyFence)(VkDevice, VkFence, const VkAllocationCallbacks*);
  typedef VkResult (VKAPI_PTR *PFN_vkResetFences)(VkDevice, uint32_t, const VkFence*);
  typedef VkResult (VKAPI_PTR *PFN_vkGetFenceStatus)(VkDevice, VkFence);
  typedef VkResult (VKAPI_PTR *PFN_vkInvalidateMappedMemoryRanges)(VkDevice, uint32_t, const VkMappedMemoryRange*);
  typedef VkResult (VKAPI_PTR *PFN_vkFlushMappedMemoryRanges)(VkDevice, uint32_t, const VkMappedMemoryRange*);
#endif

#include "wnn_smollm3_full_gpu_spv.h"

#ifndef S3_MAX_SEQ_LEN
  #define S3_MAX_SEQ_LEN 16640
#endif
#ifndef S3_MAX_BATCH
  #define S3_MAX_BATCH 8
#endif
#ifndef S3_MAX_PREFILL_BATCH
  #define S3_MAX_PREFILL_BATCH 64
#endif
#define S3_ROPE_THETA 5000000.0f
#define S3_RMS_EPS 1e-6f
#define S2_GPU_ROPE_THETA 10000.0f
#define S2_GPU_ROPE_BASE_LEN 2048
#define S2_GPU_RMS_EPS 1e-5f
#define S3_ATTN_SPLITS 4
#define S3_MAX_LAYERS 36
#define CBA_CHUNK_SIZE 16
#define CBA_OVERLAP_SIZE 8
#define CBA_START_LAYER 24
#define CBA_END_LAYER 33
#define NUM_CBA_LAYERS (CBA_END_LAYER - CBA_START_LAYER + 1)
#define NUM_VRAM_SHARDS 4
#define MAX_LM_HEAD_SLICE 64128u
#define STAGING_CHUNK_BYTES (64ULL * 1024ULL * 1024ULL)

static const int S3_NO_ROPE_LAYERS[S3_MAX_LAYERS] = {
    0, 0, 0, 1,  0, 0, 0, 1,  0, 0, 0, 1,  0, 0, 0, 1,
    0, 0, 0, 1,  0, 0, 0, 1,  0, 0, 0, 1,  0, 0, 0, 1,
    0, 0, 0, 1
};

typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int max_seq_len;
    int head_dim;
} S3Config;

typedef struct {
    uint32_t shard_idx;
    uint32_t w_u32_offset;
    uint32_t alpha_u32_offset;
    int n_out;
    int n_in;
} GPUWeightRef;

typedef struct {
    GPUWeightRef q_proj, k_proj, v_proj, o_proj;
    GPUWeightRef gate_proj, up_proj, down_proj;
} S3GPULayerWeights;

typedef struct {
    S3Config config;
    float rms_eps;
    float rope_theta;
    bool is_smollm3;
    int cba_start_layer;
    int cba_end_layer;
    int num_cba_layers;
    float* embed_tokens; // Host RAM
    S3GPULayerWeights* layers;
    GPUWeightRef lm_head;
} S3Model;

typedef struct {
    uint32_t u[16];
} S3PushConsts;

enum {
    PIPE_MATMUL = 0,
    PIPE_MATMUL_PREFILL = 1,
    PIPE_RMSNORM_QUANT = 2,
    PIPE_SWIGLU_QUANT = 3,
    PIPE_ROPE_KV_STORE = 4,
    PIPE_FLASH_ATTN_SPLIT = 5,
    PIPE_ATTN_REDUCE_QUANT = 6,
    PIPE_CBA_ACCUM_BATCH = 7,
    PIPE_HD64_ROPE_KV_STORE = 8,
    PIPE_HD64_FLASH_ATTN_SPLIT = 9,
    PIPE_HD64_ATTN_REDUCE_QUANT = 10,
    PIPE_HD64_CBA_ACCUM_BATCH = 11,
    NUM_FULL_PIPES = 12
};

typedef struct {
    // StateU32 offsets (uint32 element indices)
    uint32_t u32_in_x;
    uint32_t u32_k_cache;
    uint32_t u32_v_cache;
    uint32_t u32_total;

    // StateF32 offsets (float element indices)
    uint32_t f32_x;
    uint32_t f32_xb;
    uint32_t f32_xb2;
    uint32_t f32_q;
    uint32_t f32_k;
    uint32_t f32_v;
    uint32_t f32_hb;
    uint32_t f32_hb2;
    uint32_t f32_ln1;
    uint32_t f32_ln2;
    uint32_t f32_final_ln;
    uint32_t f32_cos;
    uint32_t f32_sin;
    uint32_t f32_k_sc;
    uint32_t f32_v_sc;
    uint32_t f32_cba_roles;
    uint32_t f32_cba_k_acc;
    uint32_t f32_cba_v_acc;
    uint32_t f32_cba_k_con;
    uint32_t f32_cba_v_con;
    uint32_t f32_cba_snap_k;
    uint32_t f32_cba_snap_v;
    uint32_t f32_att_partial;
    uint32_t f32_logits;
    uint32_t f32_total;
} S3GPUOffsets;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    VkQueue computeQueue;
    uint32_t queueFamilyIndex;
    VkCommandPool cmdPool;
    VkCommandBuffer cmd;
    VkDescriptorSetLayout descSetLayout;
    VkPipelineLayout pipelineLayout;
    VkPipeline pipes[NUM_FULL_PIPES];
    VkDescriptorPool descPool;
    VkDescriptorSet descSets[NUM_VRAM_SHARDS];
    VkFence fence;

    VkBuffer buf_state_u32;
    VkDeviceMemory mem_state_u32;
    VkDeviceSize state_u32_bytes;

    VkBuffer buf_state_f32;
    VkDeviceMemory mem_state_f32;
    VkDeviceSize state_f32_bytes;

    VkBuffer buf_io;
    VkDeviceMemory mem_io;
    float* map_io;
    bool io_is_coherent;
    VkDeviceSize io_bytes;

    VkBuffer shard_bufs[NUM_VRAM_SHARDS];
    VkDeviceMemory shard_mems[NUM_VRAM_SHARDS];
    uint64_t shard_bytes[NUM_VRAM_SHARDS];

    uint32_t vendor_id;
    bool is_discrete;
    int safe_prefill_batch;

    S3GPUOffsets off;
} S3GPUContext;

static S3GPUContext g_s3;

#define VK_FUNC(name) static PFN_##name pfn_##name = NULL
VK_FUNC(vkCreateInstance);
VK_FUNC(vkDestroyInstance);
VK_FUNC(vkEnumeratePhysicalDevices);
VK_FUNC(vkGetPhysicalDeviceProperties);
VK_FUNC(vkGetPhysicalDeviceQueueFamilyProperties);
VK_FUNC(vkGetPhysicalDeviceMemoryProperties);
VK_FUNC(vkCreateDevice);
VK_FUNC(vkDestroyDevice);
VK_FUNC(vkGetDeviceQueue);
VK_FUNC(vkCreateBuffer);
VK_FUNC(vkDestroyBuffer);
VK_FUNC(vkGetBufferMemoryRequirements);
VK_FUNC(vkAllocateMemory);
VK_FUNC(vkFreeMemory);
VK_FUNC(vkBindBufferMemory);
VK_FUNC(vkMapMemory);
VK_FUNC(vkUnmapMemory);
VK_FUNC(vkCreateShaderModule);
VK_FUNC(vkDestroyShaderModule);
VK_FUNC(vkCreateDescriptorSetLayout);
VK_FUNC(vkDestroyDescriptorSetLayout);
VK_FUNC(vkCreatePipelineLayout);
VK_FUNC(vkDestroyPipelineLayout);
VK_FUNC(vkCreateComputePipelines);
VK_FUNC(vkDestroyPipeline);
VK_FUNC(vkCreateDescriptorPool);
VK_FUNC(vkDestroyDescriptorPool);
VK_FUNC(vkAllocateDescriptorSets);
VK_FUNC(vkUpdateDescriptorSets);
VK_FUNC(vkCreateCommandPool);
VK_FUNC(vkDestroyCommandPool);
VK_FUNC(vkAllocateCommandBuffers);
VK_FUNC(vkFreeCommandBuffers);
VK_FUNC(vkBeginCommandBuffer);
VK_FUNC(vkEndCommandBuffer);
VK_FUNC(vkCmdBindPipeline);
VK_FUNC(vkCmdBindDescriptorSets);
VK_FUNC(vkCmdPushConstants);
VK_FUNC(vkCmdDispatch);
VK_FUNC(vkCmdCopyBuffer);
VK_FUNC(vkCmdPipelineBarrier);
VK_FUNC(vkQueueSubmit);
VK_FUNC(vkQueueWaitIdle);
VK_FUNC(vkCreateFence);
VK_FUNC(vkDestroyFence);
VK_FUNC(vkResetFences);
VK_FUNC(vkGetFenceStatus);
VK_FUNC(vkInvalidateMappedMemoryRanges);
VK_FUNC(vkFlushMappedMemoryRanges);
#undef VK_FUNC

static inline uint32_t s3_f2u(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(uint32_t));
    return u;
}

static inline double wnn_time_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static bool s3_load_vulkan_library(void) {
#ifdef _WIN32
    HMODULE hVk = LoadLibraryA("vulkan-1.dll");
    if (!hVk) {
        fprintf(stderr, "Error: Could not load vulkan-1.dll. Install latest GPU drivers.\n");
        return false;
    }
    #define LOAD_VK(name) do { \
        pfn_##name = (PFN_##name)GetProcAddress(hVk, #name); \
        if (!pfn_##name) { fprintf(stderr, "Missing Vulkan symbol: %s\n", #name); return false; } \
    } while (0)
#else
    void* hVk = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!hVk) hVk = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!hVk) { fprintf(stderr, "Error: Could not load libvulkan.so.1 (%s).\n", dlerror()); return false; }
    #define LOAD_VK(name) do { \
        pfn_##name = (PFN_##name)dlsym(hVk, #name); \
        if (!pfn_##name) { fprintf(stderr, "Missing Vulkan symbol: %s\n", #name); return false; } \
    } while (0)
#endif
    LOAD_VK(vkCreateInstance);
    LOAD_VK(vkDestroyInstance);
    LOAD_VK(vkEnumeratePhysicalDevices);
    LOAD_VK(vkGetPhysicalDeviceProperties);
    LOAD_VK(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_VK(vkGetPhysicalDeviceMemoryProperties);
    LOAD_VK(vkCreateDevice);
    LOAD_VK(vkDestroyDevice);
    LOAD_VK(vkGetDeviceQueue);
    LOAD_VK(vkCreateBuffer);
    LOAD_VK(vkDestroyBuffer);
    LOAD_VK(vkGetBufferMemoryRequirements);
    LOAD_VK(vkAllocateMemory);
    LOAD_VK(vkFreeMemory);
    LOAD_VK(vkBindBufferMemory);
    LOAD_VK(vkMapMemory);
    LOAD_VK(vkUnmapMemory);
    LOAD_VK(vkCreateShaderModule);
    LOAD_VK(vkDestroyShaderModule);
    LOAD_VK(vkCreateDescriptorSetLayout);
    LOAD_VK(vkDestroyDescriptorSetLayout);
    LOAD_VK(vkCreatePipelineLayout);
    LOAD_VK(vkDestroyPipelineLayout);
    LOAD_VK(vkCreateComputePipelines);
    LOAD_VK(vkDestroyPipeline);
    LOAD_VK(vkCreateDescriptorPool);
    LOAD_VK(vkDestroyDescriptorPool);
    LOAD_VK(vkAllocateDescriptorSets);
    LOAD_VK(vkUpdateDescriptorSets);
    LOAD_VK(vkCreateCommandPool);
    LOAD_VK(vkDestroyCommandPool);
    LOAD_VK(vkAllocateCommandBuffers);
    LOAD_VK(vkFreeCommandBuffers);
    LOAD_VK(vkBeginCommandBuffer);
    LOAD_VK(vkEndCommandBuffer);
    LOAD_VK(vkCmdBindPipeline);
    LOAD_VK(vkCmdBindDescriptorSets);
    LOAD_VK(vkCmdPushConstants);
    LOAD_VK(vkCmdDispatch);
    LOAD_VK(vkCmdCopyBuffer);
    LOAD_VK(vkCmdPipelineBarrier);
    LOAD_VK(vkQueueSubmit);
    LOAD_VK(vkQueueWaitIdle);
    LOAD_VK(vkCreateFence);
    LOAD_VK(vkDestroyFence);
    LOAD_VK(vkResetFences);
    LOAD_VK(vkGetFenceStatus);
    LOAD_VK(vkInvalidateMappedMemoryRanges);
    LOAD_VK(vkFlushMappedMemoryRanges);
    #undef LOAD_VK
    return true;
}

static uint32_t s3_align16_u32(uint64_t val) {
    return (uint32_t)((val + 15ull) & ~15ull);
}

static uint32_t s3_layer_to_shard(int layer_idx, int n_layers) {
    if (layer_idx < 0) return NUM_VRAM_SHARDS - 1;
    int per = (n_layers + (NUM_VRAM_SHARDS - 2)) / (NUM_VRAM_SHARDS - 1);
    int s = layer_idx / per;
    if (s >= NUM_VRAM_SHARDS - 1) s = NUM_VRAM_SHARDS - 2;
    return (uint32_t)s;
}

static uint32_t s3_find_mem(
    VkPhysicalDevice phys, uint32_t typeFilter,
    VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref, VkMemoryPropertyFlags avoid
) {
    VkPhysicalDeviceMemoryProperties mp;
    pfn_vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    int best = -1, best_sc = -999999;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (!(typeFilter & (1u << i))) continue;
        VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if ((f & req) != req) continue;
        int sc = 1000;
        if ((f & pref) == pref) sc += 500;
        else {
            if (f & (pref & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) sc += 250;
            if (f & (pref & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) sc += 250;
        }
        if (f & avoid) sc -= 1000;
        if (sc > best_sc) { best_sc = sc; best = (int)i; }
    }
    if (best >= 0) return (uint32_t)best;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((typeFilter & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    fprintf(stderr, "Error: No suitable Vulkan memory type (required=0x%x).\n", req);
    exit(1);
}

static uint32_t s3_create_vk_buf(
    VkDevice dev, VkPhysicalDevice phys, VkDeviceSize sz, VkBufferUsageFlags usage,
    VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref, VkMemoryPropertyFlags avoid,
    VkBuffer* out_b, VkDeviceMemory* out_m
) {
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sz, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    if (pfn_vkCreateBuffer(dev, &bi, NULL, out_b) != VK_SUCCESS) {
        fprintf(stderr, "Error: vkCreateBuffer failed (%.2f MB).\n", sz / (1024.0 * 1024.0));
        exit(1);
    }
    VkMemoryRequirements mr;
    pfn_vkGetBufferMemoryRequirements(dev, *out_b, &mr);
    uint32_t idx = s3_find_mem(phys, mr.memoryTypeBits ? mr.memoryTypeBits : 1u, req, pref, avoid);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = idx
    };
    if (pfn_vkAllocateMemory(dev, &ai, NULL, out_m) != VK_SUCCESS) {
        fprintf(stderr, "Error: vkAllocateMemory failed (%.2f MB).\n", mr.size / (1024.0 * 1024.0));
        exit(1);
    }
    pfn_vkBindBufferMemory(dev, *out_b, *out_m, 0);
    return idx;
}

static bool s3_init_vulkan(int requested_gpu_idx, bool list_only) {
    if (!s3_load_vulkan_library()) return false;

    VkApplicationInfo appInfo = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "SmolLM3_FullGPU_WNN",
        .applicationVersion = VK_MAKE_VERSION(2, 0, 0),
        .pEngineName = "WNN_Vulkan_FlashKV",
        .engineVersion = VK_MAKE_VERSION(2, 0, 0),
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo instInfo = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &appInfo};
    if (pfn_vkCreateInstance(&instInfo, NULL, &g_s3.instance) != VK_SUCCESS) {
        fprintf(stderr, "Error: vkCreateInstance failed.\n");
        return false;
    }

    uint32_t dc = 0;
    pfn_vkEnumeratePhysicalDevices(g_s3.instance, &dc, NULL);
    if (dc == 0) { fprintf(stderr, "Error: No Vulkan GPUs found.\n"); return false; }
    VkPhysicalDevice* devs = (VkPhysicalDevice*)malloc(sizeof(VkPhysicalDevice) * dc);
    pfn_vkEnumeratePhysicalDevices(g_s3.instance, &dc, devs);

    if (list_only) {
        printf("\nDetected Vulkan Devices (%u):\n", dc);
        for (uint32_t i = 0; i < dc; i++) {
            VkPhysicalDeviceProperties props;
            VkPhysicalDeviceMemoryProperties mp;
            pfn_vkGetPhysicalDeviceProperties(devs[i], &props);
            pfn_vkGetPhysicalDeviceMemoryProperties(devs[i], &mp);
            uint64_t vram = 0;
            for (uint32_t h = 0; h < mp.memoryHeapCount; h++) {
                if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) vram += mp.memoryHeaps[h].size;
            }
            printf("  [%u] %s (Vendor: 0x%04x, Type: %d, DeviceVRAM: %.2f GiB, MaxSSBO: %.2f GiB)\n",
                   i, props.deviceName, props.vendorID, props.deviceType,
                   vram / (1024.0 * 1024.0 * 1024.0),
                   props.limits.maxStorageBufferRange / (1024.0 * 1024.0 * 1024.0));
        }
        free(devs);
        return true;
    }

    int chosen = -1;
    if (requested_gpu_idx >= 0 && (uint32_t)requested_gpu_idx < dc) {
        chosen = requested_gpu_idx;
    } else {
        int best_r = -1;
        for (uint32_t i = 0; i < dc; i++) {
            VkPhysicalDeviceProperties p;
            pfn_vkGetPhysicalDeviceProperties(devs[i], &p);
            int r = 10;
            if (p.vendorID == 0x10de && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) r = 100;
            else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) r = 80;
            else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) r = 50;
            else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) r = 30;
            if (r > best_r) { best_r = r; chosen = (int)i; }
        }
    }

    g_s3.physicalDevice = devs[chosen];
    VkPhysicalDeviceProperties tp;
    pfn_vkGetPhysicalDeviceProperties(g_s3.physicalDevice, &tp);
    free(devs);
    g_s3.vendor_id = tp.vendorID;
    g_s3.is_discrete = (tp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
    g_s3.safe_prefill_batch = g_s3.is_discrete ? S3_MAX_PREFILL_BATCH : 12;
    printf("[GPU] Selected [%d]: %s (Vendor: 0x%04x, DeviceID: 0x%04x, %s, default prefill batch=%d)\n",
           chosen, tp.deviceName, tp.vendorID, tp.deviceID,
           g_s3.is_discrete ? "Discrete" : "Integrated", g_s3.safe_prefill_batch);

    uint32_t qc = 0;
    pfn_vkGetPhysicalDeviceQueueFamilyProperties(g_s3.physicalDevice, &qc, NULL);
    VkQueueFamilyProperties* qp = (VkQueueFamilyProperties*)malloc(sizeof(VkQueueFamilyProperties) * qc);
    pfn_vkGetPhysicalDeviceQueueFamilyProperties(g_s3.physicalDevice, &qc, qp);
    int cq = -1;
    for (uint32_t i = 0; i < qc; i++) {
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { cq = (int)i; break; }
    }
    free(qp);
    if (cq < 0) { fprintf(stderr, "Error: Selected GPU has no Vulkan compute queue.\n"); return false; }
    g_s3.queueFamilyIndex = (uint32_t)cq;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dq = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = g_s3.queueFamilyIndex, .queueCount = 1, .pQueuePriorities = &prio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &dq
    };
    if (pfn_vkCreateDevice(g_s3.physicalDevice, &dci, NULL, &g_s3.device) != VK_SUCCESS) {
        fprintf(stderr, "Error: vkCreateDevice failed.\n"); return false;
    }
    pfn_vkGetDeviceQueue(g_s3.device, g_s3.queueFamilyIndex, 0, &g_s3.computeQueue);

    VkCommandPoolCreateInfo cp = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = g_s3.queueFamilyIndex
    };
    pfn_vkCreateCommandPool(g_s3.device, &cp, NULL, &g_s3.cmdPool);
    VkCommandBufferAllocateInfo ca = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g_s3.cmdPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    pfn_vkAllocateCommandBuffers(g_s3.device, &ca, &g_s3.cmd);

    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    pfn_vkCreateFence(g_s3.device, &fi, NULL, &g_s3.fence);

    VkDescriptorSetLayoutBinding binds[3] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutCreateInfo dsl = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3, .pBindings = binds
    };
    pfn_vkCreateDescriptorSetLayout(g_s3.device, &dsl, NULL, &g_s3.descSetLayout);

    VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(S3PushConsts)};
    VkPipelineLayoutCreateInfo pl = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &g_s3.descSetLayout,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr
    };
    pfn_vkCreatePipelineLayout(g_s3.device, &pl, NULL, &g_s3.pipelineLayout);

    const unsigned char* bins[NUM_FULL_PIPES] = {
        wnn_full_matmul_spv, wnn_full_matmul_prefill_spv, wnn_full_rmsnorm_quant_spv, wnn_full_swiglu_quant_spv,
        wnn_full_rope_kv_store_spv, wnn_full_flash_attn_split_spv,
        wnn_full_attn_reduce_quant_spv, wnn_full_cba_accum_batch_spv,
        wnn_hd64_rope_kv_store_spv, wnn_hd64_flash_attn_split_spv,
        wnn_hd64_attn_reduce_quant_spv, wnn_hd64_cba_accum_batch_spv
    };
    const unsigned int lens[NUM_FULL_PIPES] = {
        wnn_full_matmul_spv_len, wnn_full_matmul_prefill_spv_len, wnn_full_rmsnorm_quant_spv_len, wnn_full_swiglu_quant_spv_len,
        wnn_full_rope_kv_store_spv_len, wnn_full_flash_attn_split_spv_len,
        wnn_full_attn_reduce_quant_spv_len, wnn_full_cba_accum_batch_spv_len,
        wnn_hd64_rope_kv_store_spv_len, wnn_hd64_flash_attn_split_spv_len,
        wnn_hd64_attn_reduce_quant_spv_len, wnn_hd64_cba_accum_batch_spv_len
    };
    for (int i = 0; i < NUM_FULL_PIPES; i++) {
        VkShaderModule sm;
        VkShaderModuleCreateInfo smi = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = lens[i], .pCode = (const uint32_t*)bins[i]
        };
        if (pfn_vkCreateShaderModule(g_s3.device, &smi, NULL, &sm) != VK_SUCCESS) {
            fprintf(stderr, "Error: vkCreateShaderModule failed for kernel %d.\n", i);
            return false;
        }
        VkComputePipelineCreateInfo cpi = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm, .pName = "main"
            },
            .layout = g_s3.pipelineLayout
        };
        if (pfn_vkCreateComputePipelines(g_s3.device, VK_NULL_HANDLE, 1, &cpi, NULL, &g_s3.pipes[i]) != VK_SUCCESS) {
            fprintf(stderr, "Error: vkCreateComputePipelines failed for kernel %d.\n", i);
            return false;
        }
        pfn_vkDestroyShaderModule(g_s3.device, sm, NULL);
    }
    return true;
}

static bool s3_load_model_and_init_gpu(S3Model* m, const char* path, int max_batch) {
    if (max_batch < 1) max_batch = 1;
    if (max_batch > S3_MAX_BATCH) max_batch = S3_MAX_BATCH;

    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Error: Cannot open SmolLM3 WNN1 '%s'.\n", path); return false; }
    char magic[4];
    int hdr[7];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "WNN1", 4) != 0 || fread(hdr, sizeof(int), 7, f) != 7) {
        fprintf(stderr, "Error: Invalid WNN1 header in '%s'.\n", path);
        fclose(f); return false;
    }
    m->config.dim = hdr[0];
    m->config.hidden_dim = hdr[1];
    m->config.n_layers = hdr[2];
    m->config.n_heads = hdr[3];
    m->config.n_kv_heads = hdr[4];
    m->config.vocab_size = hdr[5];
    m->config.max_seq_len = hdr[6];
    m->config.head_dim = m->config.dim / m->config.n_heads;
    m->is_smollm3 = (m->config.dim > 1024 && m->config.vocab_size > 65536);
    m->rms_eps = m->is_smollm3 ? S3_RMS_EPS : S2_GPU_RMS_EPS;
    m->rope_theta = m->is_smollm3 ? S3_ROPE_THETA : S2_GPU_ROPE_THETA;
    if (m->is_smollm3) {
        m->cba_start_layer = CBA_START_LAYER;
        m->cba_end_layer = CBA_END_LAYER;
        m->num_cba_layers = m->cba_end_layer - m->cba_start_layer + 1;
    } else if (m->config.n_layers >= 30) {
        m->cba_start_layer = 20;
        m->cba_end_layer = 29;
        m->num_cba_layers = 10;
    } else {
        m->cba_start_layer = 0;
        m->cba_end_layer = -1;
        m->num_cba_layers = 0;
    }

    int dim = m->config.dim, hidden = m->config.hidden_dim, n_layers = m->config.n_layers;
    int hd = m->config.head_dim, kv_dim = m->config.n_kv_heads * hd;
    int max_scratch_batch = S3_MAX_PREFILL_BATCH;
    if (max_scratch_batch < max_batch) max_scratch_batch = max_batch;
    size_t cba_layers_alloc = (size_t)m->num_cba_layers;
    if (hd != 128 && hd != 64) {
        fprintf(stderr, "Error: Unsupported head_dim=%d (only 64 and 128 supported).\n", hd);
        fclose(f); return false;
    }

    size_t embed_bytes = (size_t)m->config.vocab_size * dim * sizeof(float);
    m->embed_tokens = (float*)malloc(embed_bytes);
    if (!m->embed_tokens || fread(m->embed_tokens, 1, embed_bytes, f) != embed_bytes) {
        fprintf(stderr, "Error: Failed reading token embeddings.\n");
        fclose(f); return false;
    }
    printf("[Host RAM] Token embeddings: %.1f MB (excluded from GPU VRAM)\n", embed_bytes / (1024.0 * 1024.0));

    // Layout StateU32 (DEVICE_LOCAL): activation scratch sized for S3_MAX_PREFILL_BATCH=32
    S3GPUOffsets* off = &g_s3.off;
    memset(off, 0, sizeof(*off));
    uint32_t max_in = (uint32_t)((hidden > dim ? hidden : dim) + 16);
    off->u32_in_x = 0;
    off->u32_k_cache = (uint32_t)max_scratch_batch * max_in;
    uint32_t kv_words_per_layer = (uint32_t)S3_MAX_SEQ_LEN * (uint32_t)(kv_dim / 4);
    off->u32_v_cache = off->u32_k_cache + (uint32_t)n_layers * kv_words_per_layer;
    off->u32_total = off->u32_v_cache + (uint32_t)n_layers * kv_words_per_layer;
    g_s3.state_u32_bytes = (VkDeviceSize)off->u32_total * sizeof(uint32_t);

    // Layout StateF32 (DEVICE_LOCAL)
    uint32_t cur = 0;
    #define F_ALLOC(field, cnt) do { off->field = cur; cur += (uint32_t)(cnt); } while (0)
    F_ALLOC(f32_x,          (size_t)max_scratch_batch * dim);
    F_ALLOC(f32_xb,         (size_t)max_scratch_batch * dim);
    F_ALLOC(f32_xb2,        (size_t)max_scratch_batch * dim);
    F_ALLOC(f32_q,          (size_t)max_scratch_batch * dim);
    F_ALLOC(f32_k,          (size_t)max_scratch_batch * kv_dim);
    F_ALLOC(f32_v,          (size_t)max_scratch_batch * kv_dim);
    F_ALLOC(f32_hb,         (size_t)max_scratch_batch * hidden);
    F_ALLOC(f32_hb2,        (size_t)max_scratch_batch * hidden);
    F_ALLOC(f32_ln1,        (size_t)n_layers * dim);
    F_ALLOC(f32_ln2,        (size_t)n_layers * dim);
    F_ALLOC(f32_final_ln,   (size_t)dim);
    F_ALLOC(f32_cos,        (size_t)S3_MAX_SEQ_LEN * (hd / 2));
    F_ALLOC(f32_sin,        (size_t)S3_MAX_SEQ_LEN * (hd / 2));
    F_ALLOC(f32_k_sc,       (size_t)n_layers * S3_MAX_SEQ_LEN * m->config.n_kv_heads);
    F_ALLOC(f32_v_sc,       (size_t)n_layers * S3_MAX_SEQ_LEN * m->config.n_kv_heads);
    F_ALLOC(f32_cba_roles,  cba_layers_alloc ? (size_t)CBA_CHUNK_SIZE * hd : 4u);
    F_ALLOC(f32_cba_k_acc,  cba_layers_alloc ? cba_layers_alloc * kv_dim : 4u);
    F_ALLOC(f32_cba_v_acc,  cba_layers_alloc ? cba_layers_alloc * kv_dim : 4u);
    F_ALLOC(f32_cba_k_con,  cba_layers_alloc ? cba_layers_alloc * (S3_MAX_SEQ_LEN / CBA_CHUNK_SIZE) * kv_dim : 4u);
    F_ALLOC(f32_cba_v_con,  cba_layers_alloc ? cba_layers_alloc * (S3_MAX_SEQ_LEN / CBA_CHUNK_SIZE) * kv_dim : 4u);
    F_ALLOC(f32_cba_snap_k, cba_layers_alloc ? (size_t)max_batch * cba_layers_alloc * kv_dim : 4u);
    F_ALLOC(f32_cba_snap_v, cba_layers_alloc ? (size_t)max_batch * cba_layers_alloc * kv_dim : 4u);
    F_ALLOC(f32_att_partial,(size_t)max_scratch_batch * m->config.n_heads * S3_ATTN_SPLITS * (size_t)(hd + 2));
    F_ALLOC(f32_logits,     (size_t)max_batch * m->config.vocab_size);
    #undef F_ALLOC
    off->f32_total = cur;
    g_s3.state_f32_bytes = (VkDeviceSize)off->f32_total * sizeof(float);

    s3_create_vk_buf(
        g_s3.device, g_s3.physicalDevice, g_s3.state_u32_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0,
        &g_s3.buf_state_u32, &g_s3.mem_state_u32
    );
    s3_create_vk_buf(
        g_s3.device, g_s3.physicalDevice, g_s3.state_f32_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0,
        &g_s3.buf_state_f32, &g_s3.mem_state_f32
    );

    size_t max_io_floats = (size_t)max_batch * m->config.vocab_size;
    size_t prefill_in_floats = (size_t)max_scratch_batch * (size_t)dim;
    size_t rope_floats = (size_t)S3_MAX_SEQ_LEN * (size_t)hd;
    if (max_io_floats < prefill_in_floats) max_io_floats = prefill_in_floats;
    if (max_io_floats < rope_floats) max_io_floats = rope_floats;
    if (max_io_floats < 262144u) max_io_floats = 262144u;
    g_s3.io_bytes = (VkDeviceSize)max_io_floats * sizeof(float);
    uint32_t io_idx = s3_create_vk_buf(
        g_s3.device, g_s3.physicalDevice, g_s3.io_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        &g_s3.buf_io, &g_s3.mem_io
    );
    VkPhysicalDeviceMemoryProperties mp;
    pfn_vkGetPhysicalDeviceMemoryProperties(g_s3.physicalDevice, &mp);
    g_s3.io_is_coherent = (mp.memoryTypes[io_idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    pfn_vkMapMemory(g_s3.device, g_s3.mem_io, 0, g_s3.io_bytes, 0, (void**)&g_s3.map_io);

    // Precompute VRAM shard byte layout
    uint64_t shard_cur[NUM_VRAM_SHARDS] = {0, 0, 0, 0};
    m->layers = (S3GPULayerWeights*)calloc((size_t)n_layers, sizeof(S3GPULayerWeights));
    for (int l = 0; l < n_layers; l++) {
        uint32_t sh = s3_layer_to_shard(l, n_layers);
        S3GPULayerWeights* lw = &m->layers[l];
        struct { GPUWeightRef* ref; int out; int in; } mats[7] = {
            {&lw->q_proj, dim, dim}, {&lw->k_proj, kv_dim, dim}, {&lw->v_proj, kv_dim, dim},
            {&lw->o_proj, dim, dim}, {&lw->gate_proj, hidden, dim}, {&lw->up_proj, hidden, dim},
            {&lw->down_proj, dim, hidden}
        };
        for (int k = 0; k < 7; k++) {
            uint64_t w_sz = (uint64_t)mats[k].out * (uint64_t)mats[k].in;
            uint64_t a_sz = (uint64_t)mats[k].out * sizeof(float);
            uint32_t w_off = s3_align16_u32(shard_cur[sh]);
            uint32_t a_off = s3_align16_u32(w_off + w_sz);
            mats[k].ref->shard_idx = sh;
            mats[k].ref->n_out = mats[k].out;
            mats[k].ref->n_in = mats[k].in;
            mats[k].ref->w_u32_offset = w_off / 4u;
            mats[k].ref->alpha_u32_offset = a_off / 4u;
            shard_cur[sh] = (uint64_t)a_off + a_sz;
        }
    }
    {
        uint32_t sh = NUM_VRAM_SHARDS - 1;
        uint64_t w_sz = (uint64_t)m->config.vocab_size * (uint64_t)dim;
        uint64_t a_sz = (uint64_t)m->config.vocab_size * sizeof(float);
        uint32_t w_off = s3_align16_u32(shard_cur[sh]);
        uint32_t a_off = s3_align16_u32(w_off + w_sz);
        m->lm_head.shard_idx = sh;
        m->lm_head.n_out = m->config.vocab_size;
        m->lm_head.n_in = dim;
        m->lm_head.w_u32_offset = w_off / 4u;
        m->lm_head.alpha_u32_offset = a_off / 4u;
        shard_cur[sh] = (uint64_t)a_off + a_sz;
    }

    uint64_t weights_vram = 0;
    for (int sh = 0; sh < NUM_VRAM_SHARDS; sh++) {
        g_s3.shard_bytes[sh] = s3_align16_u32(shard_cur[sh]);
        weights_vram += g_s3.shard_bytes[sh];
        s3_create_vk_buf(
            g_s3.device, g_s3.physicalDevice, g_s3.shard_bytes[sh],
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            &g_s3.shard_bufs[sh], &g_s3.shard_mems[sh]
        );
    }
    uint64_t total_vram = weights_vram + (uint64_t)g_s3.state_u32_bytes + (uint64_t)g_s3.state_f32_bytes;
    printf("[GPU VRAM Total] %.2f GiB (%.1f MB weights + %.1f MB Packed KV/FlashAttn/%dk State)\n",
           total_vram / (1024.0 * 1024.0 * 1024.0),
           weights_vram / (1024.0 * 1024.0),
           (g_s3.state_u32_bytes + g_s3.state_f32_bytes) / (1024.0 * 1024.0),
           S3_MAX_SEQ_LEN / 1000);

    // Stream weights via single staging buffer into VRAM
    VkBuffer st_buf; VkDeviceMemory st_mem;
    s3_create_vk_buf(
        g_s3.device, g_s3.physicalDevice, STAGING_CHUNK_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &st_buf, &st_mem
    );
    uint8_t* map_st = NULL;
    pfn_vkMapMemory(g_s3.device, st_mem, 0, STAGING_CHUNK_BYTES, 0, (void**)&map_st);

    VkCommandBuffer copyCmd;
    VkCommandBufferAllocateInfo ca = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g_s3.cmdPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    pfn_vkAllocateCommandBuffers(g_s3.device, &ca, &copyCmd);

    #define COPY_STAGING(dst_buf, dst_off_bytes, bytes_len) do { \
        VkCommandBufferBeginInfo _bg = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}; \
        pfn_vkBeginCommandBuffer(copyCmd, &_bg); \
        VkBufferCopy _reg = {.srcOffset = 0, .dstOffset = (dst_off_bytes), .size = (bytes_len)}; \
        pfn_vkCmdCopyBuffer(copyCmd, st_buf, (dst_buf), 1, &_reg); \
        pfn_vkEndCommandBuffer(copyCmd); \
        VkSubmitInfo _sub = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &copyCmd}; \
        pfn_vkQueueSubmit(g_s3.computeQueue, 1, &_sub, VK_NULL_HANDLE); \
        pfn_vkQueueWaitIdle(g_s3.computeQueue); \
    } while (0)

    #define UPLOAD_MATRIX(rp) do { \
        uint64_t _wb = (uint64_t)(rp)->n_out * (uint64_t)(rp)->n_in; \
        uint64_t _ab = (uint64_t)(rp)->n_out * sizeof(float); \
        uint64_t _pairs[2][2] = {{(uint64_t)(rp)->w_u32_offset * 4ull, _wb}, {(uint64_t)(rp)->alpha_u32_offset * 4ull, _ab}}; \
        uint32_t _sh = (rp)->shard_idx; \
        for (int _p = 0; _p < 2; _p++) { \
            uint64_t _rem = _pairs[_p][1], _off = 0, _base = _pairs[_p][0]; \
            while (_rem > 0) { \
                uint64_t _ch = _rem > STAGING_CHUNK_BYTES ? STAGING_CHUNK_BYTES : _rem; \
                if (fread(map_st, 1, _ch, f) != _ch) { fprintf(stderr, "Truncated WNN1 weights.\n"); fclose(f); return false; } \
                COPY_STAGING(g_s3.shard_bufs[_sh], _base + _off, _ch); \
                _off += _ch; _rem -= _ch; \
            } \
        } \
    } while (0)

    float* ln1_host = (float*)malloc((size_t)n_layers * dim * sizeof(float));
    float* ln2_host = (float*)malloc((size_t)n_layers * dim * sizeof(float));
    float* fln_host = (float*)malloc((size_t)dim * sizeof(float));

    printf("[GPU DMA] Streaming weights, norms, RoPE tables & Hadamard roles to VRAM...\n");
    for (int l = 0; l < n_layers; l++) {
        S3GPULayerWeights* lw = &m->layers[l];
        if (fread(ln1_host + (size_t)l * dim, sizeof(float), dim, f) != (size_t)dim) { fclose(f); return false; }
        UPLOAD_MATRIX(&lw->q_proj); UPLOAD_MATRIX(&lw->k_proj); UPLOAD_MATRIX(&lw->v_proj); UPLOAD_MATRIX(&lw->o_proj);
        if (fread(ln2_host + (size_t)l * dim, sizeof(float), dim, f) != (size_t)dim) { fclose(f); return false; }
        UPLOAD_MATRIX(&lw->gate_proj); UPLOAD_MATRIX(&lw->up_proj); UPLOAD_MATRIX(&lw->down_proj);
    }
    if (fread(fln_host, sizeof(float), dim, f) != (size_t)dim) { fclose(f); return false; }
    UPLOAD_MATRIX(&m->lm_head);
    #undef UPLOAD_MATRIX
    fclose(f);

    // Upload LN1, LN2, Final LN, RoPE cos/sin, Hadamard roles directly into DEVICE_LOCAL StateF32
    memcpy(map_st, ln1_host, (size_t)n_layers * dim * sizeof(float));
    COPY_STAGING(g_s3.buf_state_f32, (uint64_t)off->f32_ln1 * sizeof(float), (uint64_t)n_layers * dim * sizeof(float));
    memcpy(map_st, ln2_host, (size_t)n_layers * dim * sizeof(float));
    COPY_STAGING(g_s3.buf_state_f32, (uint64_t)off->f32_ln2 * sizeof(float), (uint64_t)n_layers * dim * sizeof(float));
    memcpy(map_st, fln_host, (size_t)dim * sizeof(float));
    COPY_STAGING(g_s3.buf_state_f32, (uint64_t)off->f32_final_ln * sizeof(float), (uint64_t)dim * sizeof(float));
    free(ln1_host); free(ln2_host); free(fln_host);

    int half = hd / 2;
    float* cos_h = (float*)map_st;
    float* sin_h = (float*)(map_st + (size_t)S3_MAX_SEQ_LEN * half * sizeof(float));
    for (int pos = 0; pos < S3_MAX_SEQ_LEN; pos++) {
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(m->rope_theta, (float)(2 * i) / (float)hd);
            float val = (float)pos * freq;
            cos_h[pos * half + i] = cosf(val);
            sin_h[pos * half + i] = sinf(val);
        }
    }
    COPY_STAGING(g_s3.buf_state_f32, (uint64_t)off->f32_cos * sizeof(float), (uint64_t)S3_MAX_SEQ_LEN * half * sizeof(float) * 2ull);

    if (m->num_cba_layers > 0) {
        float* roles_h = (float*)map_st;
        for (int j = 0; j < CBA_CHUNK_SIZE; j++) {
            for (int i = 0; i < hd; i++) {
                unsigned xval = (unsigned)(j & i);
                int pop = 0;
                while (xval) { pop ^= (xval & 1u); xval >>= 1u; }
                roles_h[j * hd + i] = pop ? -1.0f : 1.0f;
            }
        }
        COPY_STAGING(g_s3.buf_state_f32, (uint64_t)off->f32_cba_roles * sizeof(float), (uint64_t)CBA_CHUNK_SIZE * hd * sizeof(float));
    }
    #undef COPY_STAGING

    pfn_vkUnmapMemory(g_s3.device, st_mem);
    pfn_vkFreeCommandBuffers(g_s3.device, g_s3.cmdPool, 1, &copyCmd);
    pfn_vkDestroyBuffer(g_s3.device, st_buf, NULL);
    pfn_vkFreeMemory(g_s3.device, st_mem, NULL);

    VkDescriptorPoolSize dps = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3 * NUM_VRAM_SHARDS};
    VkDescriptorPoolCreateInfo dpc = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = NUM_VRAM_SHARDS, .poolSizeCount = 1, .pPoolSizes = &dps
    };
    pfn_vkCreateDescriptorPool(g_s3.device, &dpc, NULL, &g_s3.descPool);
    VkDescriptorSetLayout lay[NUM_VRAM_SHARDS];
    for (int i = 0; i < NUM_VRAM_SHARDS; i++) lay[i] = g_s3.descSetLayout;
    VkDescriptorSetAllocateInfo dsa = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = g_s3.descPool, .descriptorSetCount = NUM_VRAM_SHARDS, .pSetLayouts = lay
    };
    pfn_vkAllocateDescriptorSets(g_s3.device, &dsa, g_s3.descSets);

    for (int sh = 0; sh < NUM_VRAM_SHARDS; sh++) {
        VkDescriptorBufferInfo bi[3] = {
            {.buffer = g_s3.buf_state_u32, .offset = 0, .range = g_s3.state_u32_bytes},
            {.buffer = g_s3.shard_bufs[sh], .offset = 0, .range = g_s3.shard_bytes[sh]},
            {.buffer = g_s3.buf_state_f32, .offset = 0, .range = g_s3.state_f32_bytes},
        };
        VkWriteDescriptorSet wr[3];
        memset(wr, 0, sizeof(wr));
        for (int b = 0; b < 3; b++) {
            wr[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[b].dstSet = g_s3.descSets[sh];
            wr[b].dstBinding = (uint32_t)b;
            wr[b].descriptorCount = 1;
            wr[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[b].pBufferInfo = &bi[b];
        }
        pfn_vkUpdateDescriptorSets(g_s3.device, 3, wr, 0, NULL);
    }
    return true;
}

static inline void s3_barrier(VkCommandBuffer cmd, VkPipelineStageFlags srcSt, VkPipelineStageFlags dstSt,
                              VkFlags srcAcc, VkFlags dstAcc) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = srcAcc, .dstAccessMask = dstAcc
    };
    pfn_vkCmdPipelineBarrier(cmd, srcSt, dstSt, 0, 1, &mb, 0, NULL, 0, NULL);
}

static inline void s3_barrier_cs(VkCommandBuffer cmd) {
    s3_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static inline void s3_cmd_matmul(VkCommandBuffer cmd, const GPUWeightRef* w, uint32_t y_off,
                                 uint32_t batch_k, uint32_t x_stride, uint32_t x_base_u32) {
    uint32_t rem = (uint32_t)w->n_out, done = 0, kw = (uint32_t)(w->n_in / 4);
    while (rem > 0) {
        uint32_t sl = rem > MAX_LM_HEAD_SLICE ? MAX_LM_HEAD_SLICE : rem;
        S3PushConsts pc = {{
            (uint32_t)w->n_in, sl, w->w_u32_offset + done * kw, w->alpha_u32_offset + done,
            y_off + done, batch_k, x_stride, (uint32_t)w->n_out, x_base_u32
        }};
        pfn_vkCmdPushConstants(cmd, g_s3.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        pfn_vkCmdDispatch(cmd, sl, 1, 1);
        done += sl; rem -= sl;
    }
}

static void s3_gpu_wait_fence(void) {
    uint32_t spin = 0;
    while (pfn_vkGetFenceStatus(g_s3.device, g_s3.fence) == VK_NOT_READY) {
        _mm_pause();
        if (++spin > 100000000u) { pfn_vkQueueWaitIdle(g_s3.computeQueue); break; }
    }
    pfn_vkResetFences(g_s3.device, 1, &g_s3.fence);
}

static inline void s3_bind_matmul_pipe(VkCommandBuffer cmd, int batch_k) {
    int pipe_id = (batch_k > S3_MAX_BATCH) ? PIPE_MATMUL_PREFILL : PIPE_MATMUL;
    pfn_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipes[pipe_id]);
}

static inline void s3_gpu_cba_restore_snap(const S3Model* m, int accept_slot) {
    if (m->num_cba_layers <= 0) return;
    uint32_t kv_dim = (uint32_t)(m->config.n_kv_heads * m->config.head_dim);
    uint64_t n_cba = (uint64_t)m->num_cba_layers;
    uint64_t cba_bytes = n_cba * kv_dim * sizeof(float);
    uint64_t slot_off = (uint64_t)accept_slot * n_cba * kv_dim;
    VkCommandBufferBeginInfo bg = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    pfn_vkBeginCommandBuffer(g_s3.cmd, &bg);
    VkBufferCopy cpy[2] = {
        {((uint64_t)g_s3.off.f32_cba_snap_k + slot_off) * 4ull, (uint64_t)g_s3.off.f32_cba_k_acc * 4ull, cba_bytes},
        {((uint64_t)g_s3.off.f32_cba_snap_v + slot_off) * 4ull, (uint64_t)g_s3.off.f32_cba_v_acc * 4ull, cba_bytes},
    };
    pfn_vkCmdCopyBuffer(g_s3.cmd, g_s3.buf_state_f32, g_s3.buf_state_f32, 2, cpy);
    pfn_vkEndCommandBuffer(g_s3.cmd);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_s3.cmd};
    pfn_vkQueueSubmit(g_s3.computeQueue, 1, &si, g_s3.fence);
    s3_gpu_wait_fence();
}

static inline void s3_gpu_update_rope_ntk(const S3Model* m, int total_expected_tokens) {
    if (m->is_smollm3) return; // SmolLM3 natively supports 64k+ with theta=5e6
    int hd = m->config.head_dim;
    int half = hd / 2;
    float rope_scale = 1.0f;
    if (total_expected_tokens > S2_GPU_ROPE_BASE_LEN) {
        rope_scale = (float)total_expected_tokens / (float)S2_GPU_ROPE_BASE_LEN;
    }
    float theta = S2_GPU_ROPE_THETA * powf(rope_scale, (float)hd / (float)(hd - 2));
    if (total_expected_tokens > S2_GPU_ROPE_BASE_LEN) {
        printf("  [Dynamic NTK-RoPE] Context=%d/%d (Scale: %.2fx | Theta: %.1f)\n",
               total_expected_tokens, S3_MAX_SEQ_LEN, rope_scale, theta);
    }
    float* cos_h = g_s3.map_io;
    float* sin_h = g_s3.map_io + (size_t)S3_MAX_SEQ_LEN * half;
    for (int pos = 0; pos < S3_MAX_SEQ_LEN; pos++) {
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(theta, (float)(2 * i) / (float)hd);
            float val = (float)pos * freq;
            cos_h[pos * half + i] = cosf(val);
            sin_h[pos * half + i] = sinf(val);
        }
    }
    if (!g_s3.io_is_coherent) {
        VkMappedMemoryRange rg = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = g_s3.mem_io, .offset = 0, .size = VK_WHOLE_SIZE};
        pfn_vkFlushMappedMemoryRanges(g_s3.device, 1, &rg);
    }
    VkCommandBufferBeginInfo bg = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    pfn_vkBeginCommandBuffer(g_s3.cmd, &bg);
    VkBufferCopy cpy[2] = {
        {0, (VkDeviceSize)g_s3.off.f32_cos * sizeof(float), (VkDeviceSize)S3_MAX_SEQ_LEN * half * sizeof(float)},
        {(VkDeviceSize)S3_MAX_SEQ_LEN * half * sizeof(float), (VkDeviceSize)g_s3.off.f32_sin * sizeof(float), (VkDeviceSize)S3_MAX_SEQ_LEN * half * sizeof(float)},
    };
    pfn_vkCmdCopyBuffer(g_s3.cmd, g_s3.buf_io, g_s3.buf_state_f32, 2, cpy);
    pfn_vkEndCommandBuffer(g_s3.cmd);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_s3.cmd};
    pfn_vkQueueSubmit(g_s3.computeQueue, 1, &si, g_s3.fence);
    s3_gpu_wait_fence();
}

static void s3_gpu_forward_batch_ex(
    const S3Model* m, const int* tokens, int pos0, int batch_k,
    bool accum_cba, bool use_cba_attn, bool compute_logits, bool all_batch_logits, float* out_logits
) {
    int max_allowed = all_batch_logits ? S3_MAX_BATCH : S3_MAX_PREFILL_BATCH;
    if (batch_k < 1) return;
    if (batch_k > max_allowed) batch_k = max_allowed;

    const S3Config* p = &m->config;
    const S3GPUOffsets* off = &g_s3.off;
    int dim = p->dim, hidden = p->hidden_dim, hd = p->head_dim;
    int kv_dim = p->n_kv_heads * hd;
    uint32_t dim_u = (uint32_t)dim, hid_u = (uint32_t)hidden;
    uint32_t xs_dim = dim_u + 1u, xs_hid = hid_u + 1u;
    uint32_t eps_bits = s3_f2u(m->rms_eps);
    uint32_t inv_sq_bits = s3_f2u(1.0f / sqrtf((float)hd));
    int p_rope = (hd == 64) ? PIPE_HD64_ROPE_KV_STORE : PIPE_ROPE_KV_STORE;
    int p_attn = (hd == 64) ? PIPE_HD64_FLASH_ATTN_SPLIT : PIPE_FLASH_ATTN_SPLIT;
    int p_red  = (hd == 64) ? PIPE_HD64_ATTN_REDUCE_QUANT : PIPE_ATTN_REDUCE_QUANT;
    int p_cba  = (hd == 64) ? PIPE_HD64_CBA_ACCUM_BATCH : PIPE_CBA_ACCUM_BATCH;

    for (int b = 0; b < batch_k; b++) {
        memcpy(g_s3.map_io + (size_t)b * dim, &m->embed_tokens[(size_t)tokens[b] * dim], (size_t)dim * sizeof(float));
    }
    if (!g_s3.io_is_coherent) {
        VkMappedMemoryRange rg = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = g_s3.mem_io, .offset = 0, .size = VK_WHOLE_SIZE};
        pfn_vkFlushMappedMemoryRanges(g_s3.device, 1, &rg);
    }

    VkCommandBuffer cmd = g_s3.cmd;
    VkCommandBufferBeginInfo bg = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    pfn_vkBeginCommandBuffer(cmd, &bg);

    // 1. Copy batch_k token embeddings into DEVICE_LOCAL StateF32[f32_x]
    VkBufferCopy em_cpy = {0, (VkDeviceSize)off->f32_x * sizeof(float), (VkDeviceSize)batch_k * dim * sizeof(float)};
    pfn_vkCmdCopyBuffer(cmd, g_s3.buf_io, g_s3.buf_state_f32, 1, &em_cpy);
    s3_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    uint32_t last_sh = UINT32_MAX;
    uint32_t kv_words_layer = (uint32_t)S3_MAX_SEQ_LEN * (uint32_t)(kv_dim / 4);
    uint32_t kv_sc_layer = (uint32_t)S3_MAX_SEQ_LEN * (uint32_t)p->n_kv_heads;
    uint32_t cba_con_layer = (uint32_t)(S3_MAX_SEQ_LEN / CBA_CHUNK_SIZE) * (uint32_t)kv_dim;

    for (int l = 0; l < p->n_layers; l++) {
        const S3GPULayerWeights* lw = &m->layers[l];
        uint32_t sh = lw->q_proj.shard_idx;
        if (sh != last_sh) {
            pfn_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipelineLayout, 0, 1, &g_s3.descSets[sh], 0, NULL);
            last_sh = sh;
        }

        // a) Optional res add (from previous layer down_proj in xb) + LN1 + quant
        {
            pfn_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipes[PIPE_RMSNORM_QUANT]);
            S3PushConsts pc = {{
                dim_u, off->f32_x, off->f32_xb, off->f32_ln1 + (uint32_t)l * dim_u,
                off->f32_xb2, off->u32_in_x, xs_dim, (l > 0) ? 1u : 0u, eps_bits
            }};
            pfn_vkCmdPushConstants(cmd, g_s3.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            pfn_vkCmdDispatch(cmd, (uint32_t)batch_k, 1, 1);
            s3_barrier_cs(cmd);
        }

        // b) Q, K, V projections
        {
            s3_bind_matmul_pipe(cmd, batch_k);
            s3_cmd_matmul(cmd, &lw->q_proj, off->f32_q, (uint32_t)batch_k, xs_dim, off->u32_in_x);
            s3_cmd_matmul(cmd, &lw->k_proj, off->f32_k, (uint32_t)batch_k, xs_dim, off->u32_in_x);
            s3_cmd_matmul(cmd, &lw->v_proj, off->f32_v, (uint32_t)batch_k, xs_dim, off->u32_in_x);
            s3_barrier_cs(cmd);
        }

        // c) RoPE + 4-bit Packed TurboQuant KV Store in DEVICE_LOCAL VRAM
        uint32_t kc_l = off->u32_k_cache + (uint32_t)l * kv_words_layer;
        uint32_t vc_l = off->u32_v_cache + (uint32_t)l * kv_words_layer;
        uint32_t ksc_l = off->f32_k_sc + (uint32_t)l * kv_sc_layer;
        uint32_t vsc_l = off->f32_v_sc + (uint32_t)l * kv_sc_layer;
        {
            uint32_t use_rope = m->is_smollm3 ? (!(l < S3_MAX_LAYERS && S3_NO_ROPE_LAYERS[l]) ? 1u : 0u) : 1u;
            pfn_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipes[p_rope]);
            S3PushConsts pc = {{
                (uint32_t)p->n_heads, (uint32_t)p->n_kv_heads, (uint32_t)hd, (uint32_t)pos0,
                off->f32_q, off->f32_k, off->f32_v, off->f32_cos, off->f32_sin,
                kc_l, vc_l, ksc_l, vsc_l, use_rope
            }};
            pfn_vkCmdPushConstants(cmd, g_s3.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            pfn_vkCmdDispatch(cmd, (uint32_t)p->n_heads, (uint32_t)batch_k, 1);
            s3_barrier_cs(cmd);
        }

        // d) Optional CBA Hadamard accum + concept commit (1 single dispatch for full batch!)
        bool in_cba_range = (m->num_cba_layers > 0 && l >= m->cba_start_layer && l <= m->cba_end_layer);
        uint32_t cba_kc_l = 0, cba_vc_l = 0;
        if (in_cba_range && (accum_cba || use_cba_attn)) {
            uint32_t lc = (uint32_t)(l - m->cba_start_layer);
            cba_kc_l = off->f32_cba_k_con + lc * cba_con_layer;
            cba_vc_l = off->f32_cba_v_con + lc * cba_con_layer;
            if (accum_cba) {
                uint32_t cba_ka_l = off->f32_cba_k_acc + lc * (uint32_t)kv_dim;
                uint32_t cba_va_l = off->f32_cba_v_acc + lc * (uint32_t)kv_dim;
                uint32_t save_snap = (all_batch_logits && batch_k <= S3_MAX_BATCH) ? 1u : 0u;
                pfn_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipes[p_cba]);
                S3PushConsts pc = {{
                    (uint32_t)p->n_kv_heads, (uint32_t)pos0, (uint32_t)batch_k,
                    off->f32_k, off->f32_v, off->f32_cba_roles, cba_ka_l, cba_va_l,
                    cba_kc_l, cba_vc_l, off->f32_cba_snap_k, off->f32_cba_snap_v,
                    lc, (uint32_t)m->num_cba_layers, save_snap
                }};
                pfn_vkCmdPushConstants(cmd, g_s3.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                pfn_vkCmdDispatch(cmd, (uint32_t)p->n_kv_heads, 1, 1);
                s3_barrier_cs(cmd);
            }
        }

        // e) Split-KV Online-Softmax FlashAttention + Reduce/Quantize
        {
            pfn_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipes[p_attn]);
            S3PushConsts pc = {{
                (uint32_t)p->n_heads, (uint32_t)p->n_kv_heads, S3_ATTN_SPLITS, (uint32_t)pos0,
                off->f32_q, kc_l, vc_l, ksc_l, vsc_l, off->f32_att_partial,
                cba_kc_l, cba_vc_l, (in_cba_range && use_cba_attn) ? 1u : 0u, inv_sq_bits
            }};
            pfn_vkCmdPushConstants(cmd, g_s3.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            pfn_vkCmdDispatch(cmd, (uint32_t)p->n_heads, S3_ATTN_SPLITS, (uint32_t)batch_k);
            s3_barrier_cs(cmd);

            pfn_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipes[p_red]);
            S3PushConsts rpc = {{
                dim_u, (uint32_t)p->n_heads, S3_ATTN_SPLITS, off->f32_att_partial,
                off->f32_xb, off->u32_in_x, xs_dim
            }};
            pfn_vkCmdPushConstants(cmd, g_s3.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
            pfn_vkCmdDispatch(cmd, (uint32_t)batch_k, 1, 1);
            s3_barrier_cs(cmd);
        }

        // f) O_proj -> xb2
        {
            s3_bind_matmul_pipe(cmd, batch_k);
            s3_cmd_matmul(cmd, &lw->o_proj, off->f32_xb2, (uint32_t)batch_k, xs_dim, off->u32_in_x);
            s3_barrier_cs(cmd);
        }

        // g) Fused res add (x += xb2) + LN2 + quant
        {
            pfn_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipes[PIPE_RMSNORM_QUANT]);
            S3PushConsts pc = {{
                dim_u, off->f32_x, off->f32_xb2, off->f32_ln2 + (uint32_t)l * dim_u,
                off->f32_xb, off->u32_in_x, xs_dim, 1u, eps_bits
            }};
            pfn_vkCmdPushConstants(cmd, g_s3.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            pfn_vkCmdDispatch(cmd, (uint32_t)batch_k, 1, 1);
            s3_barrier_cs(cmd);
        }

        // h) Gate + Up -> hb, hb2
        {
            s3_bind_matmul_pipe(cmd, batch_k);
            s3_cmd_matmul(cmd, &lw->gate_proj, off->f32_hb, (uint32_t)batch_k, xs_dim, off->u32_in_x);
            s3_cmd_matmul(cmd, &lw->up_proj, off->f32_hb2, (uint32_t)batch_k, xs_dim, off->u32_in_x);
            s3_barrier_cs(cmd);
        }

        // i) Fused SwiGLU + quant
        {
            pfn_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipes[PIPE_SWIGLU_QUANT]);
            S3PushConsts pc = {{hid_u, off->f32_hb, off->f32_hb2, off->u32_in_x, xs_hid}};
            pfn_vkCmdPushConstants(cmd, g_s3.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            pfn_vkCmdDispatch(cmd, (uint32_t)batch_k, 1, 1);
            s3_barrier_cs(cmd);
        }

        // j) Down_proj -> xb (accumulated into x at start of next layer / final LN)
        {
            s3_bind_matmul_pipe(cmd, batch_k);
            s3_cmd_matmul(cmd, &lw->down_proj, off->f32_xb, (uint32_t)batch_k, xs_hid, off->u32_in_x);
            s3_barrier_cs(cmd);
        }
    }

    if (compute_logits) {
        uint32_t lm_sh = m->lm_head.shard_idx;
        if (lm_sh != last_sh) {
            pfn_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipelineLayout, 0, 1, &g_s3.descSets[lm_sh], 0, NULL);
        }
        uint32_t out_b = (all_batch_logits || batch_k == 1) ? (uint32_t)batch_k : 1u;
        uint32_t tok_skip = (all_batch_logits || batch_k == 1) ? 0u : ((uint32_t)(batch_k - 1) * dim_u);

        pfn_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_s3.pipes[PIPE_RMSNORM_QUANT]);
        S3PushConsts fpc = {{
            dim_u, off->f32_x + tok_skip, off->f32_xb + tok_skip, off->f32_final_ln,
            off->f32_xb2, off->u32_in_x, xs_dim, 1u, eps_bits
        }};
        pfn_vkCmdPushConstants(cmd, g_s3.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
        pfn_vkCmdDispatch(cmd, out_b, 1, 1);
        s3_barrier_cs(cmd);

        s3_bind_matmul_pipe(cmd, (int)out_b);
        s3_cmd_matmul(cmd, &m->lm_head, off->f32_logits, out_b, xs_dim, off->u32_in_x);

        s3_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);

        VkDeviceSize log_bytes = (VkDeviceSize)out_b * (VkDeviceSize)p->vocab_size * sizeof(float);
        VkBufferCopy log_cpy = {(VkDeviceSize)off->f32_logits * sizeof(float), 0, log_bytes};
        pfn_vkCmdCopyBuffer(cmd, g_s3.buf_state_f32, g_s3.buf_io, 1, &log_cpy);
    }

    pfn_vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    pfn_vkQueueSubmit(g_s3.computeQueue, 1, &si, g_s3.fence);
    s3_gpu_wait_fence();

    if (compute_logits && out_logits) {
        uint32_t out_b = (all_batch_logits || batch_k == 1) ? (uint32_t)batch_k : 1u;
        if (!g_s3.io_is_coherent) {
            VkMappedMemoryRange rg = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = g_s3.mem_io, .offset = 0, .size = VK_WHOLE_SIZE};
            pfn_vkInvalidateMappedMemoryRanges(g_s3.device, 1, &rg);
        }
        memcpy(out_logits, g_s3.map_io, (size_t)out_b * (size_t)p->vocab_size * sizeof(float));
    }
}

static void s3_gpu_forward_batch(
    const S3Model* m, const int* tokens, int pos0, int batch_k,
    bool enable_cba, bool compute_logits, bool all_batch_logits, float* out_logits
) {
    s3_gpu_forward_batch_ex(m, tokens, pos0, batch_k, enable_cba, enable_cba, compute_logits, all_batch_logits, out_logits);
}

// =========================================================================
// GPU Prefix KV + CBA Concept Bank Persistence (Zero-Retraining Prefill Skip)
// =========================================================================

typedef struct {
    char magic[4];       // "WGB1"
    int32_t version;     // 1
    int32_t n_prefix;
    int32_t n_layers;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t vocab_size;
    int32_t has_cba;
    int32_t cba_start;
    int32_t cba_end;
    int32_t num_cba_layers;
    int32_t chunk_size;
    int32_t num_chunks;
} S3GpuPrefixBankHeader;

typedef struct {
    int n_prefix;
    bool has_cba;
    int n_layers;
    int n_kv_heads;
    int head_dim;
    int vocab_size;
    int num_cba_layers;
    int num_chunks;
    int* tokens;
    float* last_logits;
    uint32_t* u32_k;
    uint32_t* u32_v;
    float* k_scale;
    float* v_scale;
    float* cba_k_con;
    float* cba_v_con;
    float* cba_k_acc;
    float* cba_v_acc;
} S3GpuPrefixBank;

static void s3_gpu_free_prefix_bank(S3GpuPrefixBank* bank) {
    if (!bank) return;
    free(bank->tokens);
    free(bank->last_logits);
    free(bank->u32_k);
    free(bank->u32_v);
    free(bank->k_scale);
    free(bank->v_scale);
    free(bank->cba_k_con);
    free(bank->cba_v_con);
    free(bank->cba_k_acc);
    free(bank->cba_v_acc);
    memset(bank, 0, sizeof(*bank));
}

static void s3_gpu_read_vk_buf(VkBuffer src_buf, VkDeviceSize src_off, void* dst_host, VkDeviceSize total_bytes) {
    VkDeviceSize done = 0;
    while (done < total_bytes) {
        VkDeviceSize chunk = total_bytes - done;
        if (chunk > g_s3.io_bytes) chunk = g_s3.io_bytes;
        VkCommandBufferBeginInfo bg = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        };
        pfn_vkBeginCommandBuffer(g_s3.cmd, &bg);
        VkBufferCopy cpy = {src_off + done, 0, chunk};
        pfn_vkCmdCopyBuffer(g_s3.cmd, src_buf, g_s3.buf_io, 1, &cpy);
        pfn_vkEndCommandBuffer(g_s3.cmd);
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_s3.cmd};
        pfn_vkQueueSubmit(g_s3.computeQueue, 1, &si, g_s3.fence);
        s3_gpu_wait_fence();
        if (!g_s3.io_is_coherent) {
            VkMappedMemoryRange rg = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = g_s3.mem_io, .offset = 0, .size = VK_WHOLE_SIZE};
            pfn_vkInvalidateMappedMemoryRanges(g_s3.device, 1, &rg);
        }
        memcpy((uint8_t*)dst_host + done, g_s3.map_io, (size_t)chunk);
        done += chunk;
    }
}

static void s3_gpu_write_vk_buf(VkBuffer dst_buf, VkDeviceSize dst_off, const void* src_host, VkDeviceSize total_bytes) {
    VkDeviceSize done = 0;
    while (done < total_bytes) {
        VkDeviceSize chunk = total_bytes - done;
        if (chunk > g_s3.io_bytes) chunk = g_s3.io_bytes;
        memcpy(g_s3.map_io, (const uint8_t*)src_host + done, (size_t)chunk);
        if (!g_s3.io_is_coherent) {
            VkMappedMemoryRange rg = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = g_s3.mem_io, .offset = 0, .size = VK_WHOLE_SIZE};
            pfn_vkFlushMappedMemoryRanges(g_s3.device, 1, &rg);
        }
        VkCommandBufferBeginInfo bg = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        };
        pfn_vkBeginCommandBuffer(g_s3.cmd, &bg);
        VkBufferCopy cpy = {0, dst_off + done, chunk};
        pfn_vkCmdCopyBuffer(g_s3.cmd, g_s3.buf_io, dst_buf, 1, &cpy);
        pfn_vkEndCommandBuffer(g_s3.cmd);
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g_s3.cmd};
        pfn_vkQueueSubmit(g_s3.computeQueue, 1, &si, g_s3.fence);
        s3_gpu_wait_fence();
        done += chunk;
    }
}

static bool s3_gpu_save_prefix_bank(const S3Model* m, const int* tokens, int n_prefix,
                                    const float* last_logits, bool enable_cba, const char* path) {
    if (!m || !tokens || !last_logits || !path || n_prefix <= 0 || n_prefix >= S3_MAX_SEQ_LEN) return false;
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "Error: Could not open '%s' for writing GPU prefix bank.\n", path);
        return false;
    }

    const S3Config* p = &m->config;
    const S3GPUOffsets* off = &g_s3.off;
    int hd = p->head_dim;
    int kv_dim = p->n_kv_heads * hd;
    int kv_words_tok = kv_dim / 4;
    bool has_cba = enable_cba && (m->num_cba_layers > 0);
    int num_chunks = has_cba ? (n_prefix / CBA_CHUNK_SIZE) : 0;

    S3GpuPrefixBankHeader hdr;
    memcpy(hdr.magic, "WGB1", 4);
    hdr.version = 1;
    hdr.n_prefix = n_prefix;
    hdr.n_layers = p->n_layers;
    hdr.n_kv_heads = p->n_kv_heads;
    hdr.head_dim = hd;
    hdr.vocab_size = p->vocab_size;
    hdr.has_cba = has_cba ? 1 : 0;
    hdr.cba_start = m->cba_start_layer;
    hdr.cba_end = m->cba_end_layer;
    hdr.num_cba_layers = m->num_cba_layers;
    hdr.chunk_size = CBA_CHUNK_SIZE;
    hdr.num_chunks = num_chunks;

    size_t row_words = (size_t)n_prefix * (size_t)kv_words_tok;
    size_t row_sc = (size_t)n_prefix * (size_t)p->n_kv_heads;
    uint32_t* tmp_u32 = (uint32_t*)malloc(row_words * sizeof(uint32_t));
    float* tmp_sc = (float*)malloc(row_sc * sizeof(float));
    bool ok = tmp_u32 && tmp_sc &&
              (fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
              (fwrite(tokens, sizeof(int), (size_t)n_prefix, f) == (size_t)n_prefix) &&
              (fwrite(last_logits, sizeof(float), (size_t)p->vocab_size, f) == (size_t)p->vocab_size);

    uint32_t kv_words_layer = (uint32_t)S3_MAX_SEQ_LEN * (uint32_t)kv_words_tok;
    uint32_t sc_layer = (uint32_t)S3_MAX_SEQ_LEN * (uint32_t)p->n_kv_heads;

    for (int l = 0; l < p->n_layers && ok; l++) {
        VkDeviceSize byte_off = (VkDeviceSize)(off->u32_k_cache + (uint32_t)l * kv_words_layer) * sizeof(uint32_t);
        s3_gpu_read_vk_buf(g_s3.buf_state_u32, byte_off, tmp_u32, (VkDeviceSize)row_words * sizeof(uint32_t));
        ok = (fwrite(tmp_u32, sizeof(uint32_t), row_words, f) == row_words);
    }
    for (int l = 0; l < p->n_layers && ok; l++) {
        VkDeviceSize byte_off = (VkDeviceSize)(off->u32_v_cache + (uint32_t)l * kv_words_layer) * sizeof(uint32_t);
        s3_gpu_read_vk_buf(g_s3.buf_state_u32, byte_off, tmp_u32, (VkDeviceSize)row_words * sizeof(uint32_t));
        ok = (fwrite(tmp_u32, sizeof(uint32_t), row_words, f) == row_words);
    }
    for (int l = 0; l < p->n_layers && ok; l++) {
        VkDeviceSize byte_off = (VkDeviceSize)(off->f32_k_sc + (uint32_t)l * sc_layer) * sizeof(float);
        s3_gpu_read_vk_buf(g_s3.buf_state_f32, byte_off, tmp_sc, (VkDeviceSize)row_sc * sizeof(float));
        ok = (fwrite(tmp_sc, sizeof(float), row_sc, f) == row_sc);
    }
    for (int l = 0; l < p->n_layers && ok; l++) {
        VkDeviceSize byte_off = (VkDeviceSize)(off->f32_v_sc + (uint32_t)l * sc_layer) * sizeof(float);
        s3_gpu_read_vk_buf(g_s3.buf_state_f32, byte_off, tmp_sc, (VkDeviceSize)row_sc * sizeof(float));
        ok = (fwrite(tmp_sc, sizeof(float), row_sc, f) == row_sc);
    }
    free(tmp_u32);
    free(tmp_sc);

    if (has_cba && ok) {
        uint32_t cba_con_layer = (uint32_t)(S3_MAX_SEQ_LEN / CBA_CHUNK_SIZE) * (uint32_t)kv_dim;
        size_t con_elems = (size_t)num_chunks * (size_t)kv_dim;
        if (con_elems > 0) {
            float* tmp_con = (float*)malloc(con_elems * sizeof(float));
            ok = (tmp_con != NULL);
            for (int lc = 0; lc < m->num_cba_layers && ok; lc++) {
                VkDeviceSize byte_off = (VkDeviceSize)(off->f32_cba_k_con + (uint32_t)lc * cba_con_layer) * sizeof(float);
                s3_gpu_read_vk_buf(g_s3.buf_state_f32, byte_off, tmp_con, (VkDeviceSize)con_elems * sizeof(float));
                ok = (fwrite(tmp_con, sizeof(float), con_elems, f) == con_elems);
            }
            for (int lc = 0; lc < m->num_cba_layers && ok; lc++) {
                VkDeviceSize byte_off = (VkDeviceSize)(off->f32_cba_v_con + (uint32_t)lc * cba_con_layer) * sizeof(float);
                s3_gpu_read_vk_buf(g_s3.buf_state_f32, byte_off, tmp_con, (VkDeviceSize)con_elems * sizeof(float));
                ok = (fwrite(tmp_con, sizeof(float), con_elems, f) == con_elems);
            }
            free(tmp_con);
        }
        size_t acc_elems = (size_t)m->num_cba_layers * (size_t)kv_dim;
        float* tmp_acc = (float*)malloc(acc_elems * sizeof(float));
        if (ok && tmp_acc) {
            s3_gpu_read_vk_buf(g_s3.buf_state_f32, (VkDeviceSize)off->f32_cba_k_acc * sizeof(float), tmp_acc, (VkDeviceSize)acc_elems * sizeof(float));
            ok = (fwrite(tmp_acc, sizeof(float), acc_elems, f) == acc_elems);
        } else {
            ok = false;
        }
        if (ok) {
            s3_gpu_read_vk_buf(g_s3.buf_state_f32, (VkDeviceSize)off->f32_cba_v_acc * sizeof(float), tmp_acc, (VkDeviceSize)acc_elems * sizeof(float));
            ok = (fwrite(tmp_acc, sizeof(float), acc_elems, f) == acc_elems);
        }
        free(tmp_acc);
    }

    long total_bytes = ftell(f);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "Error: Failed writing GPU prefix bank '%s'.\n", path);
        return false;
    }
    size_t cba_only_bytes = has_cba
        ? ((size_t)m->num_cba_layers * ((size_t)num_chunks * 2 + 2) * (size_t)kv_dim * sizeof(float))
        : 0;
    printf("  [GPU Bank Saved] %s | %d tokens | Total: %.2f MB (CBA concepts: %.1f KB)\n",
           path, n_prefix, (double)total_bytes / (1024.0 * 1024.0), (double)cba_only_bytes / 1024.0);
    return true;
}

static bool s3_gpu_load_prefix_bank(const S3Model* m, const char* path, S3GpuPrefixBank* out) {
    memset(out, 0, sizeof(*out));
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open GPU prefix bank '%s'.\n", path);
        return false;
    }
    S3GpuPrefixBankHeader hdr;
    const S3Config* p = &m->config;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "WGB1", 4) != 0 || hdr.version != 1) {
        fprintf(stderr, "Error: '%s' is not a valid WGB1 GPU prefix bank.\n", path);
        fclose(f);
        return false;
    }
    if (hdr.n_prefix <= 0 || hdr.n_prefix >= S3_MAX_SEQ_LEN ||
        hdr.n_layers != p->n_layers || hdr.n_kv_heads != p->n_kv_heads ||
        hdr.head_dim != p->head_dim || hdr.vocab_size != p->vocab_size ||
        hdr.num_cba_layers != m->num_cba_layers || hdr.cba_start != m->cba_start_layer ||
        hdr.cba_end != m->cba_end_layer || hdr.chunk_size != CBA_CHUNK_SIZE) {
        fprintf(stderr, "Error: GPU prefix bank '%s' architecture/seq mismatch.\n", path);
        fclose(f);
        return false;
    }

    int n = hdr.n_prefix;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int kv_words_tok = kv_dim / 4;
    out->n_prefix = n;
    out->has_cba = (hdr.has_cba != 0);
    out->n_layers = p->n_layers;
    out->n_kv_heads = p->n_kv_heads;
    out->head_dim = p->head_dim;
    out->vocab_size = p->vocab_size;
    out->num_cba_layers = hdr.num_cba_layers;
    out->num_chunks = hdr.num_chunks;

    size_t words_all = (size_t)p->n_layers * (size_t)n * (size_t)kv_words_tok;
    size_t sc_all = (size_t)p->n_layers * (size_t)n * (size_t)p->n_kv_heads;
    out->tokens = (int*)malloc((size_t)n * sizeof(int));
    out->last_logits = (float*)malloc((size_t)p->vocab_size * sizeof(float));
    out->u32_k = (uint32_t*)malloc(words_all * sizeof(uint32_t));
    out->u32_v = (uint32_t*)malloc(words_all * sizeof(uint32_t));
    out->k_scale = (float*)malloc(sc_all * sizeof(float));
    out->v_scale = (float*)malloc(sc_all * sizeof(float));

    bool ok = out->tokens && out->last_logits && out->u32_k && out->u32_v && out->k_scale && out->v_scale;
    if (ok) ok = (fread(out->tokens, sizeof(int), (size_t)n, f) == (size_t)n);
    if (ok) ok = (fread(out->last_logits, sizeof(float), (size_t)p->vocab_size, f) == (size_t)p->vocab_size);
    if (ok) ok = (fread(out->u32_k, sizeof(uint32_t), words_all, f) == words_all);
    if (ok) ok = (fread(out->u32_v, sizeof(uint32_t), words_all, f) == words_all);
    if (ok) ok = (fread(out->k_scale, sizeof(float), sc_all, f) == sc_all);
    if (ok) ok = (fread(out->v_scale, sizeof(float), sc_all, f) == sc_all);

    if (ok && out->has_cba) {
        size_t con_all = (size_t)hdr.num_cba_layers * (size_t)hdr.num_chunks * (size_t)kv_dim;
        size_t acc_all = (size_t)hdr.num_cba_layers * (size_t)kv_dim;
        if (con_all > 0) {
            out->cba_k_con = (float*)malloc(con_all * sizeof(float));
            out->cba_v_con = (float*)malloc(con_all * sizeof(float));
            ok = out->cba_k_con && out->cba_v_con &&
                 (fread(out->cba_k_con, sizeof(float), con_all, f) == con_all) &&
                 (fread(out->cba_v_con, sizeof(float), con_all, f) == con_all);
        }
        if (ok) {
            out->cba_k_acc = (float*)malloc(acc_all * sizeof(float));
            out->cba_v_acc = (float*)malloc(acc_all * sizeof(float));
            ok = out->cba_k_acc && out->cba_v_acc &&
                 (fread(out->cba_k_acc, sizeof(float), acc_all, f) == acc_all) &&
                 (fread(out->cba_v_acc, sizeof(float), acc_all, f) == acc_all);
        }
    }

    fclose(f);
    if (!ok) {
        s3_gpu_free_prefix_bank(out);
        fprintf(stderr, "Error: Truncated/corrupted GPU prefix bank '%s'.\n", path);
        return false;
    }
    return true;
}

static void s3_gpu_apply_prefix_bank(const S3Model* m, const S3GpuPrefixBank* bank, float* out_logits) {
    const S3Config* p = &m->config;
    const S3GPUOffsets* off = &g_s3.off;
    int n = bank->n_prefix;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int kv_words_tok = kv_dim / 4;
    size_t row_words = (size_t)n * (size_t)kv_words_tok;
    size_t row_sc = (size_t)n * (size_t)p->n_kv_heads;
    uint32_t kv_words_layer = (uint32_t)S3_MAX_SEQ_LEN * (uint32_t)kv_words_tok;
    uint32_t sc_layer = (uint32_t)S3_MAX_SEQ_LEN * (uint32_t)p->n_kv_heads;

    for (int l = 0; l < p->n_layers; l++) {
        VkDeviceSize dst_off = (VkDeviceSize)(off->u32_k_cache + (uint32_t)l * kv_words_layer) * sizeof(uint32_t);
        s3_gpu_write_vk_buf(g_s3.buf_state_u32, dst_off, &bank->u32_k[(size_t)l * row_words], (VkDeviceSize)row_words * sizeof(uint32_t));
    }
    for (int l = 0; l < p->n_layers; l++) {
        VkDeviceSize dst_off = (VkDeviceSize)(off->u32_v_cache + (uint32_t)l * kv_words_layer) * sizeof(uint32_t);
        s3_gpu_write_vk_buf(g_s3.buf_state_u32, dst_off, &bank->u32_v[(size_t)l * row_words], (VkDeviceSize)row_words * sizeof(uint32_t));
    }
    for (int l = 0; l < p->n_layers; l++) {
        VkDeviceSize dst_off = (VkDeviceSize)(off->f32_k_sc + (uint32_t)l * sc_layer) * sizeof(float);
        s3_gpu_write_vk_buf(g_s3.buf_state_f32, dst_off, &bank->k_scale[(size_t)l * row_sc], (VkDeviceSize)row_sc * sizeof(float));
    }
    for (int l = 0; l < p->n_layers; l++) {
        VkDeviceSize dst_off = (VkDeviceSize)(off->f32_v_sc + (uint32_t)l * sc_layer) * sizeof(float);
        s3_gpu_write_vk_buf(g_s3.buf_state_f32, dst_off, &bank->v_scale[(size_t)l * row_sc], (VkDeviceSize)row_sc * sizeof(float));
    }

    if (bank->has_cba && m->num_cba_layers > 0) {
        uint32_t cba_con_layer = (uint32_t)(S3_MAX_SEQ_LEN / CBA_CHUNK_SIZE) * (uint32_t)kv_dim;
        size_t con_elems = (size_t)bank->num_chunks * (size_t)kv_dim;
        if (con_elems > 0) {
            for (int lc = 0; lc < m->num_cba_layers; lc++) {
                VkDeviceSize dst_off = (VkDeviceSize)(off->f32_cba_k_con + (uint32_t)lc * cba_con_layer) * sizeof(float);
                s3_gpu_write_vk_buf(g_s3.buf_state_f32, dst_off, &bank->cba_k_con[(size_t)lc * con_elems], (VkDeviceSize)con_elems * sizeof(float));
            }
            for (int lc = 0; lc < m->num_cba_layers; lc++) {
                VkDeviceSize dst_off = (VkDeviceSize)(off->f32_cba_v_con + (uint32_t)lc * cba_con_layer) * sizeof(float);
                s3_gpu_write_vk_buf(g_s3.buf_state_f32, dst_off, &bank->cba_v_con[(size_t)lc * con_elems], (VkDeviceSize)con_elems * sizeof(float));
            }
        }
        size_t acc_elems = (size_t)m->num_cba_layers * (size_t)kv_dim;
        s3_gpu_write_vk_buf(g_s3.buf_state_f32, (VkDeviceSize)off->f32_cba_k_acc * sizeof(float), bank->cba_k_acc, (VkDeviceSize)acc_elems * sizeof(float));
        s3_gpu_write_vk_buf(g_s3.buf_state_f32, (VkDeviceSize)off->f32_cba_v_acc * sizeof(float), bank->cba_v_acc, (VkDeviceSize)acc_elems * sizeof(float));
    }
    if (out_logits) {
        memcpy(out_logits, bank->last_logits, (size_t)p->vocab_size * sizeof(float));
    }
}

#endif /* WNN_SMOLLM3_GPU_CORE_H */
