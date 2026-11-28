/*===========================================================
  COURSE PROJECT
  Cardiovascular Risk Factors and Mortality Analytics
  Dataset: HEART
  Platform: SAS Studio

  STEP 1: DATA UNDERSTANDING
  STEP 2: DATA QUALITY ASSESSMENT

  IMPORTANT:
  The original HEART dataset is NOT modified in these steps.
===========================================================*/


/*===========================================================
  STEP 1: DATA UNDERSTANDING
===========================================================*/


/*-----------------------------------------------------------
  1.1 Dataset Structure
  Shows variables, types, formats and dataset information
-----------------------------------------------------------*/

title "STEP 1.1 - Dataset Structure";

proc contents data=HEART;
run;


/*-----------------------------------------------------------
  1.2 Total Number of Records
-----------------------------------------------------------*/

title "STEP 1.2 - Total Number of Records";

proc sql;
    select count(*) as Total_Records
    from HEART;
quit;


/*-----------------------------------------------------------
  1.3 Display First 10 Records
-----------------------------------------------------------*/

title "STEP 1.3 - Sample Records";

proc print data=HEART(obs=10);
run;


/*-----------------------------------------------------------
  1.4 Numerical Variable Summary
-----------------------------------------------------------*/

title "STEP 1.4 - Numerical Variable Summary";

proc means data=HEART
           n
           nmiss
           mean
           median
           std
           min
           max;

    var AgeCHDdiag
        AgeAtStart
        Height
        Weight
        Diastolic
        Systolic
        MRW
        Smoking
        AgeAtDeath
        Cholesterol;
run;


/*-----------------------------------------------------------
  1.5 Categorical Variable Frequencies
-----------------------------------------------------------*/

title "STEP 1.5 - Categorical Variable Frequencies";

proc freq data=HEART;

    tables
        Status
        Sex
        DeathCause
        Chol_Status
        BP_Status
        Weight_Status
        Smoking_Status
        / missing;

run;


/*-----------------------------------------------------------
  1.6 Outcome Distribution
-----------------------------------------------------------*/

title "STEP 1.6 - Mortality Status Distribution";

proc freq data=HEART;
    tables Status;
run;


/*-----------------------------------------------------------
  1.7 Mortality Status by Sex
-----------------------------------------------------------*/

title "STEP 1.7 - Mortality Status by Sex";

proc freq data=HEART;
    tables Status*Sex / chisq;
run;


/*-----------------------------------------------------------
  1.8 Mortality Status by Smoking Status
-----------------------------------------------------------*/

title "STEP 1.8 - Mortality Status by Smoking Status";

proc freq data=HEART;
    tables Status*Smoking_Status / chisq;
run;


/*-----------------------------------------------------------
  1.9 Mortality Status by Blood Pressure Status
-----------------------------------------------------------*/

title "STEP 1.9 - Mortality Status by Blood Pressure Status";

proc freq data=HEART;
    tables Status*BP_Status / chisq;
run;


/*-----------------------------------------------------------
  1.10 Mortality Status by Cholesterol Status
-----------------------------------------------------------*/

title "STEP 1.10 - Mortality Status by Cholesterol Status";

proc freq data=HEART;
    tables Status*Chol_Status / chisq;
run;


/*-----------------------------------------------------------
  1.11 Mortality Status by Weight Status
-----------------------------------------------------------*/

title "STEP 1.11 - Mortality Status by Weight Status";

proc freq data=HEART;
    tables Status*Weight_Status / chisq;
run;


/*-----------------------------------------------------------
  1.12 Numerical Variables by Mortality Status
-----------------------------------------------------------*/

title "STEP 1.12 - Numerical Variables by Mortality Status";

proc means data=HEART
           mean
           median
           std
           min
           max
           n
           nmiss;

    class Status;

    var AgeAtStart
        Height
        Weight
        Diastolic
        Systolic
        MRW
        Smoking
        Cholesterol;
run;


/*-----------------------------------------------------------
  1.13 Death Cause Analysis
  DeathCause is meaningful primarily for deceased participants
-----------------------------------------------------------*/

title "STEP 1.13 - Causes of Death";

proc freq data=HEART;
    where Status = "Dead";
    tables DeathCause / missing;
run;


/*-----------------------------------------------------------
  1.14 Death Cause by Sex
-----------------------------------------------------------*/

title "STEP 1.14 - Cause of Death by Sex";

proc freq data=HEART;
    where Status = "Dead";
    tables DeathCause*Sex / chisq;
run;


/*===========================================================
  STEP 2: DATA QUALITY ASSESSMENT
===========================================================*/


/*-----------------------------------------------------------
  2.1 Check Duplicate Records
-----------------------------------------------------------*/

title "STEP 2.1 - Duplicate Record Check";

proc sort data=HEART
          out=HEART_SORTED
          nodupkey
          dupout=HEART_DUPLICATES;

    by _all_;

run;


/* Number of duplicate records */

proc sql;
    select count(*) as Duplicate_Records
    from HEART_DUPLICATES;
quit;


/*-----------------------------------------------------------
  2.2 Missing Values in Numerical Variables
-----------------------------------------------------------*/

title "STEP 2.2 - Missing Numerical Values";

proc means data=HEART
           n
           nmiss;

    var AgeCHDdiag
        Height
        Weight
        Diastolic
        Systolic
        MRW
        Smoking
        AgeAtDeath
        Cholesterol;

run;


/*-----------------------------------------------------------
  2.3 Missing Values by Mortality Status
-----------------------------------------------------------*/

title "STEP 2.3 - Missing Values by Mortality Status";

proc means data=HEART
           n
           nmiss;

    class Status;

    var AgeCHDdiag
        Height
        Weight
        MRW
        Smoking
        AgeAtDeath
        Cholesterol;

run;


/*-----------------------------------------------------------
  2.4 Missing Values in Categorical Variables
-----------------------------------------------------------*/

title "STEP 2.4 - Missing Categorical Values";

proc freq data=HEART;

    tables
        Status
        Sex
        DeathCause
        Chol_Status
        BP_Status
        Weight_Status
        Smoking_Status
        / missing;

run;


/*-----------------------------------------------------------
  2.5 Check Height / Weight / MRW Missing Records
-----------------------------------------------------------*/

title "STEP 2.5 - Missing Height Weight MRW Records";

proc print data=HEART;

    where missing(Height)
       or missing(Weight)
       or missing(MRW);

    var Status
        Sex
        AgeAtStart
        Height
        Weight
        MRW
        Diastolic
        Systolic
        Smoking
        Cholesterol;

run;


/*-----------------------------------------------------------
  2.6 Check Missing Cholesterol Records
-----------------------------------------------------------*/

title "STEP 2.6 - Missing Cholesterol Records";

proc print data=HEART;

    where missing(Cholesterol);

    var Status
        Sex
        AgeAtStart
        Systolic
        Diastolic
        Cholesterol
        Chol_Status;

run;


/*-----------------------------------------------------------
  2.7 Check Missing Smoking Records
-----------------------------------------------------------*/

title "STEP 2.7 - Missing Smoking Records";

proc print data=HEART;

    where missing(Smoking);

    var Status
        Sex
        AgeAtStart
        Smoking
        Smoking_Status;

run;


/*-----------------------------------------------------------
  2.8 Check Missing AgeCHDdiag
-----------------------------------------------------------*/

title "STEP 2.8 - Age at CHD Diagnosis";

proc means data=HEART
           n
           nmiss
           mean
           median
           min
           max;

    class Status;

    var AgeCHDdiag;

run;


/*-----------------------------------------------------------
  2.9 Check Missing AgeAtDeath
-----------------------------------------------------------*/

title "STEP 2.9 - Age at Death";

proc means data=HEART
           n
           nmiss
           mean
           median
           min
           max;

    class Status;

    var AgeAtDeath;

run;


/*===========================================================
  STEP 2.10 - INITIAL OUTLIER SCREENING
===========================================================*/


/* Age */

title "STEP 2.10A - Age Outlier Screening";

proc sgplot data=HEART;
    vbox AgeAtStart;
    title "Age at Start - Outlier Screening";
run;


/* Weight */

title "STEP 2.10B - Weight Outlier Screening";

proc sgplot data=HEART;
    vbox Weight;
    title "Weight - Outlier Screening";
run;


/* Systolic BP */

title "STEP 2.10C - Systolic BP Outlier Screening";

proc sgplot data=HEART;
    vbox Systolic;
    title "Systolic Blood Pressure - Outlier Screening";
run;


/* Diastolic BP */

title "STEP 2.10D - Diastolic BP Outlier Screening";

proc sgplot data=HEART;
    vbox Diastolic;
    title "Diastolic Blood Pressure - Outlier Screening";
run;


/* Cholesterol */

title "STEP 2.10E - Cholesterol Outlier Screening";

proc sgplot data=HEART;
    vbox Cholesterol;
    title "Cholesterol - Outlier Screening";
run;


/* Smoking */

title "STEP 2.10F - Smoking Outlier Screening";

proc sgplot data=HEART;
    vbox Smoking;
    title "Smoking - Outlier Screening";
run;


/*===========================================================
  END OF STEP 1 + STEP 2
===========================================================*/

title;