-- The airline: one row for every member, and one for every member and month
create or replace view members as
select "Loyalty Number" as id, "Loyalty Card" as card, "Province" as province, "Education" as education, "Marital Status" as family, "Gender" as gender,
       "Salary" as salary, "CLV" as value, ("Enrollment Type" <> 'Standard')::int as promotion,
       "Enrollment Year" as joined_year, "Enrollment Month" as joined_month,
       ("Enrollment Year" - 2017) * 12 + "Enrollment Month" as joined,          -- month 1 is January 2017
       ("Cancellation Year" - 2017) * 12 + "Cancellation Month" as cancelled
from read_csv(getvariable('airline') || '/Customer Loyalty History.csv', header = true);

create or replace view months as                                                -- the same member and month can stand there twice: the parts are added up
select "Loyalty Number" as id, ("Year" - 2017) * 12 + "Month" as month, sum("Total Flights") as flights, sum("Distance") as distance,
       sum("Points Accumulated") as earned, sum("Points Redeemed") as redeemed, count(*) as rows
from read_csv(getvariable('airline') || '/Customer Flight Activity.csv', header = true)
group by all;
