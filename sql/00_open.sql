-- The original files are read where they are, once, into the memory of this connection. Nothing is written to the disk.
create or replace temp table client as select * from read_csv(getvariable('telephone') || '/Client.csv', header = true, nullstr = ['', 'NA'], sample_size = 50000);
create or replace temp table record as select * from read_csv(getvariable('telephone') || '/Record.csv', header = true, nullstr = ['', 'NA'], sample_size = 50000);
