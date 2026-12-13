
int product_state(gtime_t time, int sat, const nav_t *nav,
                  double *position, double *clock)
{
    return pephpos(time, sat, nav, position, clock, NULL, NULL);
}
