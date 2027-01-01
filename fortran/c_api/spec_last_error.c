#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* Thread-local error state (lives in TLS .tbss; 0 bytes added to static .bss). */
static _Thread_local int32_t g_last_err_code = 0;
static _Thread_local char g_last_err_msg[256] = {0};

static size_t msspec_strnlen(const char *s, size_t maxlen) {
    size_t n = 0;
    while (n < maxlen && s[n] != '\0') {
        n++;
    }
    return n;
}

void msspec_set_last_error(int32_t code, const char *msg) {
    g_last_err_code = code;
    if (code == 0 || msg == NULL) {
        g_last_err_msg[0] = '\0';
        return;
    }
    size_t n = msspec_strnlen(msg, sizeof(g_last_err_msg) - 1);
    memcpy(g_last_err_msg, msg, n);
    g_last_err_msg[n] = '\0';
}

int32_t msspec_last_error(char *buf, int32_t buf_len) {
    if (buf != NULL && buf_len > 0) {
        size_t max_copy = (size_t)buf_len - 1;
        size_t n = msspec_strnlen(g_last_err_msg, max_copy);
        memcpy(buf, g_last_err_msg, n);
        buf[n] = '\0';
    }
    return g_last_err_code;
}
