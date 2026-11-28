/*===============================================================
   COURSE PROJECT
   DATA SCIENCE AND ANALYTICS

   PROJECT:
   Cardiovascular Risk Factors and Mortality Analysis

   FILE:
   03_Feature_Engineering.sas

   PURPOSE:
   Create meaningful analytical features from HEART_ANALYSIS
================================================================*/


/*===============================================================
   STEP 1 - CREATE FEATURE ENGINEERING DATASET
================================================================*/

title "STEP 1 - Feature Engineering";

DATA WORK.HEART_FEATURES;
    SET WORK.HEART_CLEAN;


    /*===========================================================
      FEATURE 1 - AGE GROUP
    ===========================================================*/

    length Age_Group_FE $15;

    if AgeAtStart < 40 then
        Age_Group_FE = "Under 40";

    else if AgeAtStart < 50 then
        Age_Group_FE = "40-49";

    else if AgeAtStart < 60 then
        Age_Group_FE = "50-59";

    else
        Age_Group_FE = "60+";


    /*===========================================================
      FEATURE 2 - BMI CATEGORY
    ===========================================================*/

    length BMI_Category_FE $15;

    if BMI < 18.5 then
        BMI_Category_FE = "Underweight";

    else if BMI < 25 then
        BMI_Category_FE = "Normal";

    else if BMI < 30 then
        BMI_Category_FE = "Overweight";

    else
        BMI_Category_FE = "Obese";


    /*===========================================================
      FEATURE 3 - BLOOD PRESSURE CATEGORY
    ===========================================================*/

    length BP_Category $20;

    if Systolic < 120 and Diastolic < 80 then
        BP_Category = "Normal";

    else if Systolic < 130 and Diastolic < 80 then
        BP_Category = "Elevated";

    else if Systolic < 140 or Diastolic < 90 then
        BP_Category = "Stage 1";

    else if Systolic >= 140 or Diastolic >= 90 then
        BP_Category = "Stage 2";

    else
        BP_Category = "Unknown";


    /*===========================================================
      FEATURE 4 - CHOLESTEROL CATEGORY
    ===========================================================*/

    length Cholesterol_Category $20;

    if Cholesterol < 200 then
        Cholesterol_Category = "Desirable";

    else if Cholesterol < 240 then
        Cholesterol_Category = "Borderline";

    else
        Cholesterol_Category = "High";


    /*===========================================================
      FEATURE 5 - SMOKING CATEGORY
    ===========================================================*/

    length Smoking_Category $20;

    if missing(Smoking) then
        Smoking_Category = "Unknown";

    else if Smoking = 0 then
        Smoking_Category = "Non-smoker";

    else if Smoking <= 5 then
        Smoking_Category = "Light";

    else if Smoking <= 15 then
        Smoking_Category = "Moderate";

    else if Smoking <= 25 then
        Smoking_Category = "Heavy";

    else
        Smoking_Category = "Very Heavy";


    /*===========================================================
      FEATURE 6 - PULSE PRESSURE

      Pulse Pressure = Systolic - Diastolic
    ===========================================================*/

    Pulse_Pressure = Systolic - Diastolic;


    /*===========================================================
      FEATURE 7 - MEAN ARTERIAL PRESSURE

      MAP = (SBP + 2*DBP) / 3
    ===========================================================*/

    Mean_Arterial_Pressure =
        (Systolic + (2 * Diastolic)) / 3;


    /*===========================================================
      FEATURE 8 - BLOOD PRESSURE RISK FLAG
    ===========================================================*/

    if Systolic >= 140 or Diastolic >= 90 then
        High_BP_Flag = 1;

    else
        High_BP_Flag = 0;


    /*===========================================================
      FEATURE 9 - HIGH CHOLESTEROL FLAG
    ===========================================================*/

    if Cholesterol >= 240 then
        High_Cholesterol_Flag = 1;

    else
        High_Cholesterol_Flag = 0;


    /*===========================================================
      FEATURE 10 - SMOKER FLAG
    ===========================================================*/

    if missing(Smoking) then
        Smoker_Flag = .;

    else if Smoking > 0 then
        Smoker_Flag = 1;

    else
        Smoker_Flag = 0;


    /*===========================================================
      FEATURE 11 - OBESITY FLAG
    ===========================================================*/

    if BMI >= 30 then
        Obesity_Flag = 1;

    else
        Obesity_Flag = 0;


    /*===========================================================
      FEATURE 12 - AGE RISK FLAG
    ===========================================================*/

    if AgeAtStart >= 50 then
        Age_Risk_Flag = 1;

    else
        Age_Risk_Flag = 0;


    /*===========================================================
      FEATURE 13 - COMBINED CARDIOVASCULAR RISK SCORE
    ===========================================================*/

    Cardiovascular_Risk_Score = 0;


    if High_BP_Flag = 1 then
        Cardiovascular_Risk_Score =
        Cardiovascular_Risk_Score + 1;


    if High_Cholesterol_Flag = 1 then
        Cardiovascular_Risk_Score =
        Cardiovascular_Risk_Score + 1;


    if Smoker_Flag = 1 then
        Cardiovascular_Risk_Score =
        Cardiovascular_Risk_Score + 1;


    if Obesity_Flag = 1 then
        Cardiovascular_Risk_Score =
        Cardiovascular_Risk_Score + 1;


    if Age_Risk_Flag = 1 then
        Cardiovascular_Risk_Score =
        Cardiovascular_Risk_Score + 1;


    /*===========================================================
      FEATURE 14 - OVERALL RISK CATEGORY
    ===========================================================*/

    length Overall_Risk_Category $15;

    if Cardiovascular_Risk_Score = 0 then
        Overall_Risk_Category = "Low";

    else if Cardiovascular_Risk_Score <= 2 then
        Overall_Risk_Category = "Moderate";

    else
        Overall_Risk_Category = "High";


    /*===========================================================
      FEATURE 15 - MORTALITY BINARY VARIABLE
    ===========================================================*/

    if Status = "Dead" then
        Mortality = 1;

    else if Status = "Alive" then
        Mortality = 0;

    else
        Mortality = .;


    /*===========================================================
      FEATURE 16 - SURVIVAL AGE

      For deceased individuals:
      AgeAtDeath is used.

      For living individuals:
      AgeAtDeath is unavailable.
    ===========================================================*/

    if Status = "Dead" then
        Survival_Age = AgeAtDeath;

    else
        Survival_Age = .;


run;


/*===============================================================
   STEP 2 - CHECK FEATURE DATASET STRUCTURE
================================================================*/

title "STEP 2 - HEART_FEATURES Structure";

proc contents data=HEART_FEATURES;
run;


/*===============================================================
   STEP 3 - CHECK NEW CATEGORICAL FEATURES
================================================================*/

title "STEP 3 - Feature Frequencies";

proc freq data=HEART_FEATURES;

    tables
        Age_Group_FE
        BMI_Category_FE
        BP_Category
        Cholesterol_Category
        Smoking_Category
        Overall_Risk_Category
        High_BP_Flag
        High_Cholesterol_Flag
        Smoker_Flag
        Obesity_Flag
        Age_Risk_Flag
        Mortality
        / missing;

run;


/*===============================================================
   STEP 4 - SUMMARY OF NUMERICAL FEATURES
================================================================*/

title "STEP 4 - Numerical Feature Summary";

proc means data=HEART_FEATURES
           n
           nmiss
           mean
           median
           std
           min
           max;

    var
        AgeAtStart
        BMI
        Systolic
        Diastolic
        Pulse_Pressure
        Mean_Arterial_Pressure
        Cholesterol
        Smoking
        Cardiovascular_Risk_Score
        Survival_Age;

run;


/*===============================================================
   STEP 5 - MORTALITY BY RISK CATEGORY
================================================================*/

title "STEP 5 - Mortality by Overall Risk Category";

proc freq data=HEART_FEATURES;

    tables Overall_Risk_Category * Status
        / chisq norow nocol nopercent;

run;


/*===============================================================
   STEP 6 - MORTALITY BY AGE GROUP
================================================================*/

title "STEP 6 - Mortality by Age Group";

proc freq data=HEART_FEATURES;

    tables Age_Group_FE * Status
        / chisq;

run;


/*===============================================================
   STEP 7 - MORTALITY BY BMI CATEGORY
================================================================*/

title "STEP 7 - Mortality by BMI Category";

proc freq data=HEART_FEATURES;

    tables BMI_Category_FE * Status
        / chisq;

run;


/*===============================================================
   STEP 8 - MORTALITY BY BLOOD PRESSURE CATEGORY
================================================================*/

title "STEP 8 - Mortality by Blood Pressure Category";

proc freq data=HEART_FEATURES;

    tables BP_Category * Status
        / chisq;

run;


/*===============================================================
   STEP 9 - MORTALITY BY SMOKING CATEGORY
================================================================*/

title "STEP 9 - Mortality by Smoking Category";

proc freq data=HEART_FEATURES;

    tables Smoking_Category * Status
        / chisq;

run;


/*===============================================================
   STEP 10 - CORRELATION ANALYSIS
================================================================*/

title "STEP 10 - Correlation Between Numerical Variables";

proc corr data=HEART_FEATURES;

    var
        AgeAtStart
        BMI
        Systolic
        Diastolic
        Cholesterol
        Smoking
        Pulse_Pressure
        Mean_Arterial_Pressure;

run;


/*===============================================================
   STEP 11 - FINAL FEATURE DATASET PREVIEW
================================================================*/

title "STEP 11 - Feature Engineered Dataset Preview";

proc print data=HEART_FEATURES(obs=20);

    var
        Status
        Sex
        AgeAtStart
        Age_Group_FE
        BMI
        BMI_Category_FE
        Systolic
        Diastolic
        BP_Category
        Cholesterol
        Cholesterol_Category
        Smoking
        Smoking_Category
        Pulse_Pressure
        Mean_Arterial_Pressure
        Cardiovascular_Risk_Score
        Overall_Risk_Category
        Mortality;

run;


/*===============================================================
   STEP 12 - SAVE FINAL FEATURE DATASET SUMMARY
================================================================*/

title "STEP 12 - Final Feature Dataset";

proc sql;

    select count(*) as Total_Records
    from HEART_FEATURES;

    select count(distinct Cardiovascular_Risk_Score)
           as Risk_Score_Categories
    from HEART_FEATURES;

quit;


/*===============================================================
   END OF FEATURE ENGINEERING
================================================================*/

title;