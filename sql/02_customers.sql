-- One row for every customer of the telephone company. Only arithmetic inside one row: whatever is learnt from many rows is learnt later, in the pipeline.
-- Left out on purpose: ethnicity, marital status and children. Who gets an offer shouldn't depend on them.
with joined as (
    select r.*, c.* exclude (Customer_ID), greatest(eqpdays, 0) / 30.4375 as handset
    from record r join client c using (Customer_ID)
), shares as (
    select *, mou_peav_Mean + mou_opkv_Mean as both_times, comp_dat_Mean + comp_vce_Mean as both_kinds from joined
)
select
    Customer_ID as id, churn::int as left_, months::int as tenure,
    ln(months)                                                     as contract_age,
    -- the handset
    handset                                                        as handset_age,
    least(handset / months, 1.2)                                   as handset_share,
    greatest(months - handset, 0)                                  as months_before_handset,
    phones / (months / 12.0)                                       as handsets_per_year,
    models / greatest(phones, 1)                                   as models_per_handset,
    hnd_price                                                      as handset_price,
    -- the bill
    rev_Mean as bill, totmrc_Mean as plan, avgrev as bill_life, totrev as bill_total, adjrev as bill_adjusted, change_rev as bill_change,
    least(greatest(totmrc_Mean / (abs(rev_Mean) + 1e-9), 0), 5)    as plan_share,
    least(greatest(ovrrev_Mean / (abs(rev_Mean) + 1e-9), 0), 5)    as overage_share,
    least(greatest(rev_Mean / (mou_Mean + 1), 0), 50)              as price_per_minute,
    least(greatest(avg3rev / (abs(avg6rev) + 1e-9), 0), 10)        as bill_trend,
    least(greatest(avg3rev / (abs(avgrev) + 1e-9), 0), 10)         as bill_against_life,
    ovrmou_Mean as overage_minutes, roam_Mean as roaming,
    -- how much they talk
    mou_Mean as minutes, totmou as minutes_total, totcalls as calls_total, avgmou as minutes_life, avgqty as calls_life, avg3mou as minutes_3, avg3qty as calls_3,
    avg6mou as minutes_6, avg6qty as calls_6, attempt_Mean as attempted, complete_Mean as completed, plcd_vce_Mean as placed, recv_vce_Mean as received,
    comp_vce_Mean as completed_voice, inonemin_Mean as short_calls, threeway_Mean as three_way, callwait_Mean as waiting, callfwdv_Mean as forwarded,
    da_Mean as directory, opk_vce_Mean as off_peak, peak_vce_Mean as peak,
    -- where it is going
    change_mou                                                     as minutes_change,
    least(avg3mou / (avg6mou + 1e-9), 10)                          as minutes_trend,
    least(avg3mou / (avgmou + 1e-9), 10)                           as minutes_against_life,
    least(mou_Mean / (avg3mou + 1e-9), 10)                         as minutes_now,
    mou_peav_Mean / (both_times + 1e-9)                            as peak_share,
    comp_dat_Mean / (both_kinds + 1e-9)                            as data_share,
    recv_vce_Mean / (recv_vce_Mean + plcd_vce_Mean + 1e-9)         as received_share,
    least(owylis_vce_Mean / (plcd_vce_Mean + 1e-9), 5)             as wireless_share,
    -- the network and the help line
    least(drop_blk_Mean / (attempt_Mean + 1), 1)                   as failed_share,
    least(drop_vce_Mean / (comp_vce_Mean + drop_vce_Mean + 1), 1)  as dropped_share,
    least(blck_vce_Mean / (attempt_Mean + 1), 1)                   as blocked_share,
    least(unan_vce_Mean / (plcd_vce_Mean + 1), 1)                  as unanswered_share,
    drop_blk_Mean as failed, custcare_Mean as help_calls, 100 * custcare_Mean / (mou_Mean + 100) as help_share, cc_mou_Mean as help_minutes,
    -- the household
    uniqsubs as lines, actvsubs as lines_active, actvsubs / greatest(uniqsubs, 1) as lines_active_share, lor as years_at_address, adults, income, numbcars as cars,
    -- yes or no
    (refurb_new is not distinct from 'R')::int as refurbished, (asl_flag is not distinct from 'Y')::int as spending_limit, (dualband is not distinct from 'Y')::int as dual_band, (creditcd is not distinct from 'Y')::int as credit_card,
    (new_cell is not distinct from 'Y')::int as new_user, (new_cell is not distinct from 'N')::int as not_new_user, coalesce(truck, 0)::int as truck, coalesce(rv, 0)::int as camper,
    -- a gap may carry news, so it is marked before it is filled
    (rev_Mean is null)::int as no_usage, (change_mou is null)::int as no_change, (avg6mou is null)::int as no_half_year, (infobase is null)::int as no_household,
    (hnd_webcap is null)::int as no_web_entry, (hnd_price is null)::int as no_price, (lor is null)::int as no_address, (income is null)::int as no_income,
    (numbcars is null)::int as no_cars, (adults is null)::int as no_adults,
    -- words
    coalesce(crclscod, 'none') as credit_class, coalesce(area, 'none') as area, coalesce(prizm_social_one, 'none') as neighbourhood, coalesce(hnd_webcap, 'none') as web,
    coalesce(ownrent, 'none') as home, coalesce(dwlltype, 'none') as dwelling, coalesce(HHstatin, 'none') as household, coalesce(dwllsize, 'none') as dwelling_size
from shares
order by id;
