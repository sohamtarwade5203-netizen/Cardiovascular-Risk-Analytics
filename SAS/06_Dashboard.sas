
/*===============================================================
  PROGRAM 06 - CARDIOVASCULAR ANALYTICS DASHBOARD

  Project:
  Cardiovascular Risk Factors and Mortality Analytics

  Input:
  WORK.HEART_FEATURES

  Dashboard sections:
  1. KPI summary
  2. Mortality distribution
  3. Age group distribution
  4. BMI category distribution
  5. Blood pressure category distribution
  6. Cholesterol category distribution
  7. Mortality proportion by age
  8. Health measurements comparison
================================================================*/

options nodate nonumber;
ods graphics on;


/*===============================================================
  SECTION 1 - VERIFY INPUT
================================================================*/

title "DASHBOARD - DATA VALIDATION";

proc contents data=WORK.HEART_FEATURES;
run;


/*===============================================================
  SECTION 2 - CREATE KPI SUMMARY
================================================================*/

proc sql;

    create table WORK.DASHBOARD_KPI as

    select

        count(*) as Total_Participants,

        sum(Status="Alive") as Alive_Participants,

        sum(Status="Dead") as Dead_Participants,

        calculated Dead_Participants /
        calculated Total_Participants
            as Mortality_Rate format=percent8.2,

        mean(AgeAtStart) as Average_Age format=8.2,

        mean(BMI) as Average_BMI format=8.2,

        mean(Systolic) as Average_Systolic_BP format=8.2,

        mean(Cholesterol) as Average_Cholesterol format=8.2

    from WORK.HEART_FEATURES;

quit;


/* Display KPI summary */

title "1. DASHBOARD - KEY PERFORMANCE INDICATORS";

proc print data=WORK.DASHBOARD_KPI noobs label;

    label
        Total_Participants="Total Participants"
        Alive_Participants="Alive Participants"
        Dead_Participants="Deceased Participants"
        Mortality_Rate="Recorded Mortality Proportion"
        Average_Age="Average Starting Age"
        Average_BMI="Average BMI"
        Average_Systolic_BP="Average Systolic BP"
        Average_Cholesterol="Average Cholesterol";

run;


/*===============================================================
  SECTION 3 - MORTALITY DISTRIBUTION
================================================================*/

title "2. MORTALITY DISTRIBUTION";

proc sgplot data=WORK.HEART_FEATURES;

    vbar Status /
        stat=freq
        datalabel;

    xaxis label="Mortality Status";

    yaxis label="Number of Participants";

run;


/*===============================================================
  SECTION 4 - AGE GROUP DISTRIBUTION
================================================================*/

title "3. PARTICIPANT DISTRIBUTION BY AGE GROUP";

proc sgplot data=WORK.HEART_FEATURES;

    vbar Age_Group_FE /
        stat=freq
        datalabel;

    xaxis label="Age Group";

    yaxis label="Number of Participants";

run;


/*===============================================================
  SECTION 5 - BMI CATEGORY DISTRIBUTION
================================================================*/

title "4. BMI CATEGORY DISTRIBUTION";

proc sgplot data=WORK.HEART_FEATURES;

    vbar BMI_Category_FE /
        stat=freq
        datalabel;

    xaxis label="BMI Category";

    yaxis label="Number of Participants";

run;


/*===============================================================
  SECTION 6 - BLOOD PRESSURE CATEGORY DISTRIBUTION
================================================================*/

title "5. BLOOD PRESSURE CATEGORY DISTRIBUTION";

proc sgplot data=WORK.HEART_FEATURES;

    vbar BP_Category /
        stat=freq
        datalabel;

    xaxis label="Blood Pressure Category";

    yaxis label="Number of Participants";

run;


/*===============================================================
  SECTION 7 - CHOLESTEROL CATEGORY DISTRIBUTION
================================================================*/

title "6. CHOLESTEROL CATEGORY DISTRIBUTION";

proc sgplot data=WORK.HEART_FEATURES;

    vbar Cholesterol_Category /
        stat=freq
        datalabel;

    xaxis label="Cholesterol Category";

    yaxis label="Number of Participants";

run;


/*===============================================================
  SECTION 8 - MORTALITY PROPORTION BY AGE GROUP
================================================================*/

title "7. OBSERVED MORTALITY PROPORTION BY AGE GROUP";

proc sgplot data=WORK.HEART_FEATURES;

    vbar Age_Group_FE /
        response=Mortality
        stat=mean
        datalabel;

    yaxis label="Observed Mortality Proportion"
          valuesformat=percent8.2;

    xaxis label="Age Group";

run;


/*===============================================================
  SECTION 9 - MORTALITY PROPORTION BY BMI CATEGORY
================================================================*/

title "8. OBSERVED MORTALITY PROPORTION BY BMI CATEGORY";

proc sgplot data=WORK.HEART_FEATURES;

    vbar BMI_Category_FE /
        response=Mortality
        stat=mean
        datalabel;

    yaxis label="Observed Mortality Proportion"
          valuesformat=percent8.2;

    xaxis label="BMI Category";

run;


/*===============================================================
  SECTION 10 - AVERAGE HEALTH MEASUREMENTS BY STATUS
================================================================*/

proc means data=WORK.HEART_FEATURES
           nway
           noprint;

    class Status;

    var AgeAtStart
        BMI
        Systolic
        Diastolic
        Cholesterol;

    output out=WORK.DASHBOARD_GROUP_SUMMARY
        mean=Mean_Age
             Mean_BMI
             Mean_Systolic
             Mean_Diastolic
             Mean_Cholesterol;

run;


title "9. AVERAGE AGE BY MORTALITY STATUS";

proc sgplot data=WORK.DASHBOARD_GROUP_SUMMARY;

    vbar Status /
        response=Mean_Age
        datalabel;

    yaxis label="Average Starting Age";

    xaxis label="Mortality Status";

run;


title "10. AVERAGE SYSTOLIC BP BY MORTALITY STATUS";

proc sgplot data=WORK.DASHBOARD_GROUP_SUMMARY;

    vbar Status /
        response=Mean_Systolic
        datalabel;

    yaxis label="Average Systolic Blood Pressure";

    xaxis label="Mortality Status";

run;


title "11. AVERAGE CHOLESTEROL BY MORTALITY STATUS";

proc sgplot data=WORK.DASHBOARD_GROUP_SUMMARY;

    vbar Status /
        response=Mean_Cholesterol
        datalabel;

    yaxis label="Average Cholesterol";

    xaxis label="Mortality Status";

run;


/*===============================================================
  SECTION 11 - DASHBOARD SUMMARY TABLE
================================================================*/

title "12. DASHBOARD - HEALTH MEASUREMENT SUMMARY";

proc print data=WORK.DASHBOARD_GROUP_SUMMARY noobs label;

    var Status
        _FREQ_
        Mean_Age
        Mean_BMI
        Mean_Systolic
        Mean_Diastolic
        Mean_Cholesterol;

    label
        Status="Mortality Status"
        _FREQ_="Participants"
        Mean_Age="Average Age"
        Mean_BMI="Average BMI"
        Mean_Systolic="Average Systolic BP"
        Mean_Diastolic="Average Diastolic BP"
        Mean_Cholesterol="Average Cholesterol";

    format
        Mean_Age
        Mean_BMI
        Mean_Systolic
        Mean_Diastolic
        Mean_Cholesterol 8.2;

run;


/*===============================================================
  SECTION 12 - FINAL DASHBOARD VALIDATION
================================================================*/

title "13. DASHBOARD DATA VALIDATION";

proc sql;

    select

        count(*) as Total_Records,

        sum(Status="Alive") as Alive_Records,

        sum(Status="Dead") as Dead_Records,

        sum(missing(BMI)) as Missing_BMI,

        sum(missing(Systolic)) as Missing_Systolic

    from WORK.HEART_FEATURES;

quit;


/*===============================================================
  END OF PROGRAM 06
================================================================*/

title;

footnote;

ods graphics off;
