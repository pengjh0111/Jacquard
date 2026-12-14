#pragma once

// Host parsing needs the declarations. Only the device pass selects instructions.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define JQ_CAP_CP_ASYNC 1
#define JQ_CAP_CACHE_HINT 1
#endif
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
#define JQ_CAP_TMA 1
#define JQ_CAP_CLUSTER 1
#define JQ_CAP_DSMEM 1
#define JQ_CAP_REMOTE_ARRIVE 1
#define JQ_CAP_ST_ASYNC 1
#define JQ_CAP_BULK 1
#define JQ_CAP_BULK_PREFETCH 1
#define JQ_CAP_PDL 1
#endif
#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define JQ_CAP_WGMMA 1
#define JQ_CAP_TMA_MULTICAST 1
#endif
#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM90_ALL) ||                               \
    defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define JQ_CAP_SETMAXNREG 1
#endif
