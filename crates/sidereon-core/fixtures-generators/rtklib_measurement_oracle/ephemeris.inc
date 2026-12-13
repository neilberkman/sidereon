
int broadcast_clock(gtime_t time, gtime_t receive, int sat, const nav_t *nav, double *clock)
{
    return ephclk(time, receive, sat, nav, clock);
}

double broadcast_tgd(gtime_t receive, int sat, const nav_t *nav)
{
    const eph_t *record = seleph(receive, sat, -1, nav);
    if (!record) abort();
    return record->tgd[0];
}
