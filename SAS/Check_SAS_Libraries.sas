/* Check available SAS libraries */

proc sql;
    select
        libname,
        engine,
        path
    from dictionary.libnames
    order by libname;
quit;

/* Check whether feature dataset exists */

%put HEART_FEATURES EXISTS: %sysfunc(exist(WORK.HEART_FEATURES));