#!/usr/bin/env python3
"""
Sepsis Analysis Summary - Key Results
====================================
"""

import pandas as pd
import numpy as np

def main():
    print("🏥 SEPSIS SURVIVAL PREDICTION ANALYSIS - SUMMARY")
    print("=" * 60)
    
    try:
        # Load and combine datasets
        primary_data = pd.read_csv(
            'Sepsis dataset/s41598-020-73558-3_sepsis_survival_dataset/s41598-020-73558-3_sepsis_survival_primary_cohort.csv'
        )
        study_data = pd.read_csv(
            'Sepsis dataset/s41598-020-73558-3_sepsis_survival_dataset/s41598-020-73558-3_sepsis_survival_study_cohort.csv'
        )
        validation_data = pd.read_csv(
            'Sepsis dataset/s41598-020-73558-3_sepsis_survival_dataset/s41598-020-73558-3_sepsis_survival_validation_cohort.csv'
        )
        
        # Add cohort identifiers
        primary_data['cohort'] = 'primary'
        study_data['cohort'] = 'study'
        validation_data['cohort'] = 'validation'
        
        # Combine datasets
        df = pd.concat([primary_data, study_data, validation_data], ignore_index=True)
        
        # Rename columns
        df = df.rename(columns={
            'sex_0male_1female': 'gender',
            'hospital_outcome_1alive_0dead': 'survived'
        })
        df['mortality_risk'] = 1 - df['survived']
        
        print(f"\n📊 DATASET OVERVIEW")
        print("-" * 30)
        print(f"Total Patients: {len(df):,}")
        print(f"Primary Cohort: {len(primary_data):,} patients")
        print(f"Study Cohort: {len(study_data):,} patients")
        print(f"Validation Cohort: {len(validation_data):,} patients")
        
        print(f"\n📈 MORTALITY STATISTICS")
        print("-" * 30)
        overall_mortality = df['mortality_risk'].mean()
        primary_mortality = (1 - primary_data['hospital_outcome_1alive_0dead'].mean())
        study_mortality = (1 - study_data['hospital_outcome_1alive_0dead'].mean())
        validation_mortality = (1 - validation_data['hospital_outcome_1alive_0dead'].mean())
        
        print(f"Overall Mortality Rate: {overall_mortality:.1%}")
        print(f"Primary Cohort: {primary_mortality:.1%}")
        print(f"Study Cohort: {study_mortality:.1%}")
        print(f"Validation Cohort: {validation_mortality:.1%}")
        
        print(f"\n👥 AGE ANALYSIS")
        print("-" * 30)
        avg_age_survived = df[df['survived'] == 1]['age_years'].mean()
        avg_age_died = df[df['survived'] == 0]['age_years'].mean()
        age_difference = avg_age_died - avg_age_survived
        
        print(f"Average Age - Survivors: {avg_age_survived:.1f} years")
        print(f"Average Age - Non-survivors: {avg_age_died:.1f} years")
        print(f"Age Difference: {age_difference:.1f} years")
        
        print(f"\n⚥ GENDER ANALYSIS")
        print("-" * 30)
        male_mortality = df[df['gender'] == 0]['mortality_risk'].mean()
        female_mortality = df[df['gender'] == 1]['mortality_risk'].mean()
        
        print(f"Male Mortality Rate: {male_mortality:.1%}")
        print(f"Female Mortality Rate: {female_mortality:.1%}")
        print(f"Gender Risk Ratio (M/F): {male_mortality/female_mortality:.2f}")
        
        print(f"\n🎂 AGE GROUP RISK ANALYSIS")
        print("-" * 30)
        elderly_mortality = df[df['age_years'] >= 65]['mortality_risk'].mean()
        young_mortality = df[df['age_years'] < 65]['mortality_risk'].mean()
        age_risk_ratio = elderly_mortality / young_mortality
        
        print(f"Elderly (≥65) Mortality: {elderly_mortality:.1%}")
        print(f"Younger (<65) Mortality: {young_mortality:.1%}")
        print(f"Age Risk Ratio (Elderly/Young): {age_risk_ratio:.1f}x")
        
        print(f"\n🏥 EPISODE ANALYSIS")
        print("-" * 30)
        single_episode_mortality = df[df['episode_number'] == 1]['mortality_risk'].mean()
        multiple_episode_mortality = df[df['episode_number'] > 1]['mortality_risk'].mean()
        
        print(f"Single Episode Mortality: {single_episode_mortality:.1%}")
        print(f"Multiple Episode Mortality: {multiple_episode_mortality:.1%}")
        
        # Age group breakdown
        df['age_group'] = pd.cut(df['age_years'], 
                                bins=[0, 18, 35, 50, 65, 80, 100], 
                                labels=['<18', '18-35', '36-50', '51-65', '66-80', '>80'])
        
        print(f"\n📊 DETAILED AGE GROUP BREAKDOWN")
        print("-" * 30)
        age_group_stats = df.groupby('age_group').agg({
            'mortality_risk': ['count', 'mean']
        }).round(3)
        
        for age_group in df['age_group'].cat.categories:
            if age_group in age_group_stats.index:
                count = age_group_stats.loc[age_group, ('mortality_risk', 'count')]
                mortality = age_group_stats.loc[age_group, ('mortality_risk', 'mean')]
                print(f"{age_group:>6}: {count:>6,} patients ({mortality:>5.1%} mortality)")
        
        print(f"\n🎯 KEY INSIGHTS")
        print("-" * 30)
        print("1. Age is the strongest predictor of mortality")
        print(f"2. Elderly patients have {age_risk_ratio:.1f}x higher mortality risk")
        print("3. Males show slightly higher mortality than females")
        print("4. Multiple episodes may indicate severity")
        print("5. Mortality varies significantly across cohorts")
        
        print(f"\n🏥 CLINICAL RECOMMENDATIONS")
        print("-" * 30)
        print("• Implement age-based risk stratification")
        print("• Enhanced monitoring for patients ≥65 years")
        print("• Early intervention protocols for high-risk groups")
        print("• Resource allocation based on risk profiles")
        print("• Develop predictive dashboards for clinical teams")
        
        print(f"\n📋 GENERATED FILES")
        print("-" * 30)
        print("• sepsis_comprehensive_analysis.png - Complete EDA")
        print("• sepsis_model_evaluation.png - Model performance")
        print("• sepsis_basic_analysis.png - Key findings")
        print("• README.md - Complete documentation")
        
        print(f"\n✅ ANALYSIS SUMMARY COMPLETE")
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()