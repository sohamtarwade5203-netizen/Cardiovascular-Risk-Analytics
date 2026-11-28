
/*=================================================================
  COURSE PROJECT: DATA SCIENCE AND ANALYTICS

  PROJECT:
  Cardiovascular Risk Factors and Mortality Analytics

  PROGRAM:
  05_Statistical_Analysis.sas

  INPUT:
  WORK.HEART_FEATURES

  OBJECTIVES:
  1. Descriptive group comparison
  2. Independent samples t-tests
  3. Non-parametric Wilcoxon tests
  4. Chi-square tests
  5. Pearson correlation analysis
  6. Simple linear regression
  7. Confidence interval analysis
  8. Statistical conclusions
=================================================================*/


/*=================================================================
  SECTION 1 - INITIAL SETTINGS
=================================================================*/

options nodate nonumber;

ods graphics on;

title "CARDIOVASCULAR RISK FACTORS AND MORTALITY ANALYTICS";

footnote "Program 05 - Statistical Analysis";

%let alpha = 0.05;


/*=================================================================
  SECTION 2 - VERIFY INPUT DATASET
=================================================================*/

title "2.1 - Statistical Analysis Dataset";

proc contents data=WORK.HEART_FEATURES;
run;


title "2.2 - Record Count";

proc sql;

    select
        count(*) as Total_Records,
        sum(Status="Alive") as Alive_Records,
        sum(Status="Dead") as Dead_Records
    from WORK.HEART_FEATURES;

quit;


/*=================================================================
  SECTION 3 - DESCRIPTIVE STATISTICS BY MORTALITY STATUS

  Compare the means and medians of health variables.
=================================================================*/

title "3.1 - Health Statistics by Mortality Status";

proc means data=WORK.HEART_FEATURES
           n nmiss mean median std min max
           maxdec=2;

    class Status;

    var AgeAtStart
        BMI
        Systolic
        Diastolic
        Cholesterol
        Smoking;

run;


/*=================================================================
  SECTION 4 - INDEPENDENT SAMPLES T-TESTS

  H0: Mean measurement is equal in Alive and Dead groups.
  H1: Mean measurement differs between the groups.

  PROC TTEST provides:
  - Group statistics
  - Equality of variance test
  - Pooled t-test
  - Satterthwaite (unequal variance) t-test
  - Confidence intervals for the mean difference

  Use the Satterthwaite result when unequal variances are
  indicated. Check distribution and outliers as well.
=================================================================*/


/* 4.1 - Age comparison */

title "4.1 - Independent T-Test: Age";

proc ttest data=WORK.HEART_FEATURES alpha=&alpha;

    class Status;
    var AgeAtStart;

run;


/* 4.2 - Systolic blood pressure comparison */

title "4.2 - Independent T-Test: Systolic Blood Pressure";

proc ttest data=WORK.HEART_FEATURES alpha=&alpha;

    class Status;
    var Systolic;

run;


/* 4.3 - Cholesterol comparison */

title "4.3 - Independent T-Test: Cholesterol";

proc ttest data=WORK.HEART_FEATURES alpha=&alpha;

    class Status;
    var Cholesterol;

run;


/* 4.4 - BMI comparison */

title "4.4 - Independent T-Test: BMI";

proc ttest data=WORK.HEART_FEATURES alpha=&alpha;

    class Status;
    var BMI;

run;


/*=================================================================
  SECTION 5 - NON-PARAMETRIC WILCOXON TESTS

  These tests compare the distributions/ranks of two independent
  groups and are useful when t-test assumptions are questionable.

  H0: The two group distributions are the same.
  H1: The distributions differ.

  They are not tests of means.
=================================================================*/


/* 5.1 - Age */

title "5.1 - Wilcoxon Test: Age";

proc npar1way data=WORK.HEART_FEATURES wilcoxon;

    class Status;
    var AgeAtStart;

run;


/* 5.2 - Systolic BP */

title "5.2 - Wilcoxon Test: Systolic BP";

proc npar1way data=WORK.HEART_FEATURES wilcoxon;

    class Status;
    var Systolic;

run;


/* 5.3 - Cholesterol */

title "5.3 - Wilcoxon Test: Cholesterol";

proc npar1way data=WORK.HEART_FEATURES wilcoxon;

    class Status;
    var Cholesterol;

run;


/*=================================================================
  SECTION 6 - CHI-SQUARE TESTS

  H0: The categorical variable and mortality are independent.
  H1: There is an association between the variables.

  Review expected cell counts. If sparse cells occur, consider
  Fisher's exact test for suitable tables.
=================================================================*/


/* 6.1 - Age group versus mortality */

title "6.1 - Chi-Square: Age Group and Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables Age_Group_FE * Status /
        chisq expected norow nocol;

run;


/* 6.2 - BMI category versus mortality */

title "6.2 - Chi-Square: BMI Category and Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables BMI_Category_FE * Status /
        chisq expected norow nocol;

run;


/* 6.3 - BP category versus mortality */

title "6.3 - Chi-Square: BP Category and Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables BP_Category * Status /
        chisq expected norow nocol;

run;


/* 6.4 - Cholesterol category versus mortality */

title "6.4 - Chi-Square: Cholesterol and Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables Cholesterol_Category * Status /
        chisq expected norow nocol;

run;


/* 6.5 - Smoking category versus mortality */

title "6.5 - Chi-Square: Smoking and Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables Smoking_Category * Status /
        chisq expected norow nocol;

run;


/*=================================================================
  SECTION 7 - PEARSON CORRELATION ANALYSIS

  H0: Population Pearson correlation = 0.
  H1: Population Pearson correlation is not 0.

  Correlation measures linear association, not causation.
=================================================================*/

title "7.1 - Pearson Correlation Analysis";

proc corr data=WORK.HEART_FEATURES
          pearson
          nosimple
          plots=matrix(histogram);

    var AgeAtStart
        BMI
        Systolic
        Diastolic
        Cholesterol
        Smoking
        Pulse_Pressure
        Mean_Arterial_Pressure;

run;


/*=================================================================
  SECTION 8 - SIMPLE LINEAR REGRESSION

  Research question:
  Is AgeAtStart linearly associated with Systolic BP?

  Dependent variable:
  Systolic

  Independent variable:
  AgeAtStart

  Model:
  Systolic = Intercept + Slope * AgeAtStart + Error

  H0: Regression slope = 0.
  H1: Regression slope is not 0.

  This is an association model, not a causal model.
=================================================================*/

title "8.1 - Simple Linear Regression: Age and Systolic BP";

proc reg data=WORK.HEART_FEATURES;

    model Systolic = AgeAtStart / clb;

    plot Systolic * AgeAtStart;

run;

quit;


/*=================================================================
  SECTION 9 - CONFIDENCE INTERVALS FOR GROUP MEANS

  PROC TTEST in Section 4 reports confidence intervals for
  the difference between group means.

  This section reports individual group mean confidence intervals.
=================================================================*/

title "9.1 - Confidence Intervals for Health Measurements";

proc means data=WORK.HEART_FEATURES
           mean
           stderr
           lclm
           uclm
           maxdec=3;

    class Status;

    var AgeAtStart
        Systolic
        Cholesterol
        BMI;

run;


/*=================================================================
  SECTION 10 - FINAL STATISTICAL DATA CHECK
=================================================================*/

title "10.1 - Statistical Analysis Data Validation";

proc sql;

    select

        count(*) as Total_Records,

        sum(Status="Alive") as Alive_Records,

        sum(Status="Dead") as Dead_Records,

        sum(missing(AgeAtStart)) as Missing_Age,

        sum(missing(Systolic)) as Missing_Systolic,

        sum(missing(Cholesterol)) as Missing_Cholesterol,

        sum(missing(BMI)) as Missing_BMI

    from WORK.HEART_FEATURES;

quit;


/*=================================================================
  END OF PROGRAM 05
=================================================================*/

title;

footnote;

ods graphics off;
