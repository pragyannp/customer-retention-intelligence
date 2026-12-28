-- A first look at both tables of the telephone company: how many rows each problem touches
with j as (select * from record r join client c using (Customer_ID)), counted as (
    select (select count(*) from client)                          as "Rows in the first table",
           (select count(*) from record)                          as "Rows in the second table",
           count(*)                                               as "Customers in both",
           count(*) - count(distinct Customer_ID)                 as "Customers who stand there twice",
           count(*) filter (eqpdays > months * 30.4375 + 30)      as "Handset older than the contract by more than a month",
           count(*) filter (eqpdays < 0)                          as "Handset with a negative age",
           count(*) filter (eqpdays is null)                      as "Handset without an age",
           count(*) filter (rev_Mean < 0)                         as "Negative bill",
           count(*) filter (rev_Mean is null)                     as "No bill and no minutes",
           count(*) filter (change_mou is null)                   as "No comparison with three months ago",
           count(*) filter (avg6mou is null)                      as "No half-year average",
           count(*) filter (infobase is null)                     as "No household answers",
           count(*) filter (numbcars is null)                     as "Number of cars unknown",
           count(*) filter (income is null)                       as "Income unknown",
           count(*) filter (months < 6)                           as "Contract shorter than six months"
    from j
)
unpivot counted on columns(*) into name "check" value rows;
