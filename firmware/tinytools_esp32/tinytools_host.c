/* Host verification binary for tinytools_core.h.
 * Usage: tinytools_host <model.ttbin> <mode: std|mtp|q8> <prompts_txt>
 * Each line in prompts_txt is space-separated uint16 token IDs.
 * Prints one line per prompt: "<passes> <tok0> <tok1> ..."
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tinytools_core.h"

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <model.ttbin> <std|mtp|q8> <prompts.txt>\n", argv[0]);
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("open ttbin"); return 2; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { perror("read ttbin"); return 3; }
    fclose(f);

    TTModel m;
    int rc = tt_init(&m, buf, (size_t)sz);
    if (rc != 0) {
        fprintf(stderr, "tt_init failed: %d\n", rc);
        return 4;
    }
    int use_mtp = (strcmp(argv[2], "mtp") == 0);
    if (strcmp(argv[2], "q8") == 0) m.use_q8_act = 1;

    FILE *pf = fopen(argv[3], "r");
    if (!pf) { perror("open prompts"); return 5; }
    char line[4096];
    uint16_t p_ids[TT_MAX_SEQ];
    uint16_t out_ids[64];

    while (fgets(line, sizeof(line), pf)) {
        uint32_t plen = 0;
        char *tok = strtok(line, " \t\r\n");
        while (tok && plen < TT_MAX_SEQ - 32) {
            p_ids[plen++] = (uint16_t)atoi(tok);
            tok = strtok(NULL, " \t\r\n");
        }
        if (plen == 0) continue;
        TTGenStats st = use_mtp
            ? tt_generate_mtp3(&m, p_ids, plen, out_ids, 32)
            : tt_generate_std(&m, p_ids, plen, out_ids, 32);
        printf("%u", st.backbone_passes);
        for (uint32_t i = 0; i < st.n_tokens; i++) {
            printf(" %u", out_ids[i]);
        }
        printf("\n");
    }

    fclose(pf);
    tt_destroy(&m);
    free(buf);
    return 0;
}
