/*====================================================
  SAVE FEATURE DATASET PERMANENTLY
====================================================*/

/* Verify temporary dataset exists */

%put HEART_FEATURES EXISTS:
    %sysfunc(exist(WORK.HEART_FEATURES));

/* Save a permanent copy */

data SASUSER.HEART_FEATURES;
    set WORK.HEART_FEATURES;
run;

/* Verify permanent dataset */

proc contents data=SASUSER.HEART_FEATURES;
run;

/* Check record count */

proc sql;
    select count(*) as Total_Records
    from SASUSER.HEART_FEATURES;
quit;