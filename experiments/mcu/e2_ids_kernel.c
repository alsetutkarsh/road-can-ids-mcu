/* E2 proposed detector: per-frame streaming update (integer only). Model tables are const (Flash). */
#include <stdint.h>
#define NIDS 106
#define MAXP 8
typedef struct { uint8_t i,j; int16_t dmin,dmax; } pair_t;
typedef struct { uint32_t mu_half_us; uint8_t maxd[8]; uint16_t maxrun[8]; uint8_t npairs; pair_t p[MAXP]; } idmodel_t;
const uint8_t  id_index[4096] = {0};            /* 0 = unknown, else 1..NIDS */
const uint32_t seen_bitmap[NIDS][8][8] = {{{0}}}; /* 256-bit value bitmap per (ID,byte) */
const idmodel_t idm[NIDS] = {{0}};
typedef struct { uint32_t last_us; uint8_t last[8]; uint16_t run[8]; uint16_t acc; uint8_t valid; } idstate_t;
static idstate_t st[NIDS+1];
/* returns 1 if alarm. tau16 = threshold scaled by 16 */
int ids_update(uint16_t can_id, const uint8_t d[8], uint32_t t_us, uint16_t tau16) {
    uint8_t k = id_index[can_id & 0xFFF];
    idstate_t *s = &st[k];
    uint16_t v;
    if (k == 0) { v = 8; }
    else {
        const idmodel_t *m = &idm[k-1]; v = 0;
        for (int b = 0; b < 8; b++) {
            uint8_t x = d[b];
            if (!((seen_bitmap[k-1][b][x >> 5] >> (x & 31)) & 1u)) v++;
            if (s->valid) {
                int dd = (int)x - (int)s->last[b]; if (dd < 0) dd = -dd;
                if (dd > m->maxd[b]) v++;
                s->run[b] = (x == s->last[b]) ? (uint16_t)(s->run[b] + 1) : 0;
                if (s->run[b] > m->maxrun[b]) v++;
            }
        }
        if (s->valid && (t_us - s->last_us) < m->mu_half_us) v++;
        for (int q = 0; q < m->npairs; q++) {
            int dd = (int)d[m->p[q].i] - (int)d[m->p[q].j];
            if (dd < m->p[q].dmin || dd > m->p[q].dmax) v++;
        }
        for (int b = 0; b < 8; b++) s->last[b] = d[b];
        s->last_us = t_us; s->valid = 1;
    }
    s->acc = (uint16_t)(s->acc - (s->acc >> 4) + v);   /* A16 <- A16 - A16/16 + v  (alpha = 1/16) */
    return s->acc > tau16;
}
