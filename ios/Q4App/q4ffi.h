// C ABI of the Rust engine (native/q4ffi). Strings are owned by Rust: free with q4_free_string.
#include <stddef.h>
#include <stdint.h>
char *q4_version(void);
char *q4_gpu_name(void);
uint64_t q4_available_memory(void);
void q4_free_string(char *s);
char *q4_bench(const char *main_path, const char *engram_path, const uint32_t *ids, size_t n_ids,
               uint32_t n_predict, int64_t cache_mb, uint64_t headroom_mb, void (*log)(const char *line));
typedef struct Q4Chat Q4Chat;
Q4Chat *q4_chat_open(const char *main_path, const char *engram_path, int64_t cache_mb, uint64_t headroom_mb,
                     void (*log)(const char *step, double seconds, const char *detail));
void q4_chat_add(Q4Chat *chat, const char *role, const char *content);
char *q4_chat_generate(Q4Chat *chat, uint32_t max_tokens, void (*on_text)(const char *piece));
char *q4_chat_info(Q4Chat *chat);
char *q4_chat_prime(Q4Chat *chat);
