/* cinemaj2k — GPU JPEG2000 encoder library for digital cinema (2K/4K DCI).
 * Self-implemented EBCOT/MQ + 9/7 DWT + PCRD rate control on CUDA.
 * Output: J2C codestream, cinema settings (CPRL, precincts 128/256, 32x32 cblk, ICT, 9/7).
 */
#ifndef CINEMAJ2K_H
#define CINEMAJ2K_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t width, height;       /* image dimensions (e.g. 2048x858, 4096x1716) */
    uint32_t num_resolutions;     /* 0 = auto (6 for 2K, 7 for 4K); else levels+1 */
    uint32_t irreversible;        /* 1 = 9/7 lossy (DCI). 0 (5/3 lossless) reserved */
    uint32_t mct;                 /* 1 = ICT (DCI X'Y'Z'), 0 = none */
    uint32_t precision;           /* bit depth, default 12 */
    uint32_t guards;              /* guard bits, default 2 */
    int32_t  rsiz;                /* -1 = auto DCI profile (2K=3, 4K=4) */
    int      quality_mode;        /* 0 = PCRD (0 bytes disables truncation), 1 = quantization step, -1 = custom QCD */
    double   quality_value;       /* mode 0: max bytes/frame; mode 1: step (e.g. 8) */
    uint32_t fps;                 /* 24 or 48; used when dci_rate_limit=1 */
    int      dci_rate_limit;      /* 1 = enforce DCI DCSS 4.3.3 frame + per-component byte caps (profile/fps auto) */
    const int* qcd_expn;          /* mode -1: per-band exponent, len 3*levels+1 */
    const int* qcd_mant;          /* mode -1: per-band mantissa */
} cinemaj2k_config_t;

typedef struct cinemaj2k_ctx cinemaj2k_ctx_t;
/* Persistent context: allocate GPU buffers once, reuse across frames.
 * A positive PCRD budget caps the complete codestream. Returns an error if
 * the smallest codestream cannot fit. Each image plane is a separate buffer.
 * Calls using one context must be serialized. Independent contexts can
 * encode concurrently, using their own CUDA streams. */
cinemaj2k_ctx_t* cinemaj2k_create(uint32_t width, uint32_t height, uint32_t num_resolutions);
void cinemaj2k_destroy(cinemaj2k_ctx_t* ctx);
int  cinemaj2k_encode_ctx(cinemaj2k_ctx_t* ctx, const cinemaj2k_config_t* cfg,
                          const uint16_t* const planes[3], uint8_t** out, size_t* out_len);

/* Optional PCRD base quantization step [1, 8]. Requires quality mode 0 and
 * a byte budget or DCI rate limits. A larger step reduces Tier-1 work and
 * can change decoded pixels. A step of 1 is equivalent to encode_ctx. */
int cinemaj2k_encode_ctx_pcrd(cinemaj2k_ctx_t* ctx, const cinemaj2k_config_t* cfg,
                              const uint16_t* const planes[3], double base_step,
                              uint8_t** out, size_t* out_len);

/* Encode one frame. planes[0..2]: host uint16 planar X'Y'Z' (precision-bit, unsigned).
 * On success returns 0, *out = malloc'd J2C (free with cinemaj2k_free), *out_len = bytes. */
int  cinemaj2k_encode(const cinemaj2k_config_t* cfg, const uint16_t* const planes[3],
                     uint8_t** out, size_t* out_len);
void cinemaj2k_free(void* p);

#ifdef __cplusplus
}
#endif
#endif