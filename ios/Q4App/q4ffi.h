// C ABI of the Rust engine (native/q4ffi). Strings are owned by Rust: free with q4_free_string.
#include <stdint.h>
char *q4_version(void);
char *q4_gpu_name(void);
uint64_t q4_available_memory(void);
void q4_free_string(char *s);
