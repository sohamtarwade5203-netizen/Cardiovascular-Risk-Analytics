
/*===============================================================
  PROGRAM 04 - EXPLORATORY DATA ANALYSIS

  Project:
  Cardiovascular Risk Factors and Mortality Analytics

  Input:
  WORK.HEART_FEATURES

  Objectives:
  1. Dataset overview
  2. Univariate analysis
  3. Bivariate analysis
  4. Categorical analysis
  5. Mortality proportion analysis
  6. Correlation analysis
  7. Scatter plots
  8. Group comparison
================================================================*/

options nodate nonumber;
ods graphics on;

title "CARDIOVASCULAR RISK FACTORS AND MORTALITY ANALYTICS";
footnote "Program 04 - Exploratory Data Analysis";


/*===============================================================
  SECTION 1 - VERIFY INPUT DATASET
================================================================*/

title "1.1 - Feature Dataset Information";

proc contents data=WORK.HEART_FEATURES;
run;

title "1.2 - Total Number of Records";

proc sql;
    select count(*) as Total_Records
    from WORK.HEART_FEATURES;
quit;


/*===============================================================
  SECTION 2 - OVERALL DATASET DISTRIBUTION
================================================================*/

title "2.1 - Mortality Distribution";

proc freq data=WORK.HEART_FEATURES;
    tables Status / missing;
run;

title "2.2 - Gender Distribution";

proc freq data=WORK.HEART_FEATURES;
    tables Sex / missing;
run;


/*===============================================================
  SECTION 3 - UNIVARIATE ANALYSIS

  Univariate analysis studies one variable at a time.
================================================================*/


/* 3.1 - Descriptive statistics */

title "3.1 - Descriptive Statistics";

proc means data=WORK.HEART_FEATURES
    n nmiss mean median std min max q1 q3 maxdec=2;

    var AgeAtStart
        Height
        Weight
        BMI
        Systolic
        Diastolic
        Cholesterol
        Smoking
        Pulse_Pressure
        Mean_Arterial_Pressure;

run;


/* 3.2 - Age distribution */

title "3.2 - Age Distribution";

proc sgplot data=WORK.HEART_FEATURES;

    histogram AgeAtStart / scale=percent;

    density AgeAtStart / type=normal;

    xaxis label="Age at Study Start";
    yaxis label="Percentage";

run;


/* 3.3 - BMI distribution */

title "3.3 - BMI Distribution";

proc sgplot data=WORK.HEART_FEATURES;

    histogram BMI / scale=percent;

    density BMI / type=normal;

    xaxis label="Body Mass Index";
    yaxis label="Percentage";

run;


/* 3.4 - Cholesterol distribution */

title "3.4 - Cholesterol Distribution";

proc sgplot data=WORK.HEART_FEATURES;

    histogram Cholesterol / scale=percent;

    density Cholesterol / type=normal;

    xaxis label="Cholesterol";
    yaxis label="Percentage";

run;


/* 3.5 - Smoking distribution */

title "3.5 - Smoking Distribution";

proc sgplot data=WORK.HEART_FEATURES;

    histogram Smoking / scale=percent;

    xaxis label="Smoking Measurement";
    yaxis label="Percentage";

run;


/*===============================================================
  SECTION 4 - BIVARIATE ANALYSIS

  Compare health measurements between Alive and Dead groups.
================================================================*/


/* 4.1 - Age by mortality status */

title "4.1 - Age by Mortality Status";

proc sgplot data=WORK.HEART_FEATURES;

    vbox AgeAtStart / category=Status;

    xaxis label="Mortality Status";
    yaxis label="Age at Study Start";

run;


/* 4.2 - BMI by mortality status */

title "4.2 - BMI by Mortality Status";

proc sgplot data=WORK.HEART_FEATURES;

    vbox BMI / category=Status;

    xaxis label="Mortality Status";
    yaxis label="BMI";

run;


/* 4.3 - Systolic BP by mortality status */

title "4.3 - Systolic Blood Pressure by Mortality Status";

proc sgplot data=WORK.HEART_FEATURES;

    vbox Systolic / category=Status;

    xaxis label="Mortality Status";
    yaxis label="Systolic Blood Pressure";

run;


/* 4.4 - Diastolic BP by mortality status */

title "4.4 - Diastolic Blood Pressure by Mortality Status";

proc sgplot data=WORK.HEART_FEATURES;

    vbox Diastolic / category=Status;

    xaxis label="Mortality Status";
    yaxis label="Diastolic Blood Pressure";

run;


/* 4.5 - Cholesterol by mortality status */

title "4.5 - Cholesterol by Mortality Status";

proc sgplot data=WORK.HEART_FEATURES;

    vbox Cholesterol / category=Status;

    xaxis label="Mortality Status";
    yaxis label="Cholesterol";

run;


/* 4.6 - Smoking by mortality status */

title "4.6 - Smoking by Mortality Status";

proc sgplot data=WORK.HEART_FEATURES;

    vbox Smoking / category=Status;

    xaxis label="Mortality Status";
    yaxis label="Smoking Measurement";

run;


/*===============================================================
  SECTION 5 - CATEGORICAL ANALYSIS

  Chi-square tests examine association between categories
  and mortality status.
================================================================*/


/* 5.1 - Age group */

title "5.1 - Age Group versus Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables Age_Group_FE * Status / chisq;

run;


/* 5.2 - BMI category */

title "5.2 - BMI Category versus Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables BMI_Category_FE * Status / chisq;

run;


/* 5.3 - Blood pressure category */

title "5.3 - Blood Pressure Category versus Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables BP_Category * Status / chisq;

run;


/* 5.4 - Cholesterol category */

title "5.4 - Cholesterol Category versus Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables Cholesterol_Category * Status / chisq;

run;


/* 5.5 - Smoking category */

title "5.5 - Smoking Category versus Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables Smoking_Category * Status / chisq;

run;


/* 5.6 - Exploratory risk category */

title "5.6 - Exploratory Risk Category versus Mortality";

proc freq data=WORK.HEART_FEATURES;

    tables Overall_Risk_Category * Status / chisq;

run;


/*===============================================================
  SECTION 6 - MORTALITY PROPORTION ANALYSIS

  Mortality = 1 means Dead.
  Mortality = 0 means Alive.

  Mean of Mortality gives the observed proportion classified
  as dead in each category.
================================================================*/


/* 6.1 - Mortality by age group */

title "6.1 - Mortality Proportion by Age Group";

proc sgplot data=WORK.HEART_FEATURES;

    vbar Age_Group_FE /
        response=Mortality
        stat=mean;

    yaxis label="Observed Mortality Proportion"
          valuesformat=percent8.2;

    xaxis label="Age Group";

run;


/* 6.2 - Mortality by BMI category */

title "6.2 - Mortality Proportion by BMI Category";

proc sgplot data=WORK.HEART_FEATURES;

    vbar BMI_Category_FE /
        response=Mortality
        stat=mean;

    yaxis label="Observed Mortality Proportion"
          valuesformat=percent8.2;

    xaxis label="BMI Category";

run;


/* 6.3 - Mortality by BP category */

title "6.3 - Mortality Proportion by BP Category";

proc sgplot data=WORK.HEART_FEATURES;

    vbar BP_Category /
        response=Mortality
        stat=mean;

    yaxis label="Observed Mortality Proportion"
          valuesformat=percent8.2;

    xaxis label="Blood Pressure Category";

run;


/* 6.4 - Mortality by cholesterol category */

title "6.4 - Mortality Proportion by Cholesterol Category";

proc sgplot data=WORK.HEART_FEATURES;

    vbar Cholesterol_Category /
        response=Mortality
        stat=mean;

    yaxis label="Observed Mortality Proportion"
          valuesformat=percent8.2;

    xaxis label="Cholesterol Category";

run;


/* 6.5 - Mortality by smoking category */

title "6.5 - Mortality Proportion by Smoking Category";

proc sgplot data=WORK.HEART_FEATURES;

    vbar Smoking_Category /
        response=Mortality
        stat=mean;

    yaxis label="Observed Mortality Proportion"
          valuesformat=percent8.2;

    xaxis label="Smoking Category";

run;


/*===============================================================
  SECTION 7 - CORRELATION ANALYSIS
================================================================*/

title "7.1 - Pearson Correlation Analysis";

proc corr data=WORK.HEART_FEATURES
          pearson
          nosimple;

    var AgeAtStart
        BMI
        Weight
        Height
        Systolic
        Diastolic
        Cholesterol
        Smoking
        Pulse_Pressure
        Mean_Arterial_Pressure;

run;


/*===============================================================
  SECTION 8 - SCATTER PLOT ANALYSIS
================================================================*/


/* 8.1 - Age versus systolic BP */

title "8.1 - Age versus Systolic Blood Pressure";

proc sgplot data=WORK.HEART_FEATURES;

    scatter x=AgeAtStart y=Systolic /
        group=Status
        transparency=0.5;

    xaxis label="Age at Study Start";
    yaxis label="Systolic Blood Pressure";

run;


/* 8.2 - BMI versus cholesterol */

title "8.2 - BMI versus Cholesterol";

proc sgplot data=WORK.HEART_FEATURES;

    scatter x=BMI y=Cholesterol /
        group=Status
        transparency=0.5;

    xaxis label="BMI";
    yaxis label="Cholesterol";

run;


/* 8.3 - Systolic versus diastolic BP */

title "8.3 - Systolic versus Diastolic Blood Pressure";

proc sgplot data=WORK.HEART_FEATURES;

    scatter x=Systolic y=Diastolic /
        group=Status
        transparency=0.5;

    xaxis label="Systolic Blood Pressure";
    yaxis label="Diastolic Blood Pressure";

run;


/*===============================================================
  SECTION 9 - GROUP SUMMARY
================================================================*/

title "9.1 - Health Measurements by Mortality Status";

proc means data=WORK.HEART_FEATURES
           n mean median std maxdec=2;

    class Status;

    var AgeAtStart
        BMI
        Systolic
        Diastolic
        Cholesterol
        Smoking
        Pulse_Pressure
        Mean_Arterial_Pressure;

run;


/*===============================================================
  SECTION 10 - FINAL DATASET VALIDATION
================================================================*/

title "10.1 - Final EDA Dataset Summary";

proc sql;

    select

        count(*) as Total_Records,

        sum(Status="Alive") as Alive_Records,

        sum(Status="Dead") as Dead_Records,

        sum(missing(BMI)) as Missing_BMI,

        sum(missing(Systolic)) as Missing_Systolic,

        sum(missing(Cholesterol)) as Missing_Cholesterol

    from WORK.HEART_FEATURES;

quit;


/*===============================================================
  END OF PROGRAM 04
================================================================*/

title;

footnote;

ods graphics off;
