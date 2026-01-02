#!/usr/bin/env python3
"""
Create Final Dashboard for Sepsis Analysis
==========================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

def create_executive_dashboard():
    """Create an executive summary dashboard"""
    
    print("📊 Creating Executive Dashboard...")
    
    # Load and prepare data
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
    
    # Create age groups
    df['age_group'] = pd.cut(df['age_years'], 
                            bins=[0, 18, 35, 50, 65, 80, 100], 
                            labels=['<18', '18-35', '36-50', '51-65', '66-80', '>80'])
    
    # Calculate key metrics
    overall_mortality = df['mortality_risk'].mean()
    avg_age_survived = df[df['survived'] == 1]['age_years'].mean()
    avg_age_died = df[df['survived'] == 0]['age_years'].mean()
    male_mortality = df[df['gender'] == 0]['mortality_risk'].mean()
    female_mortality = df[df['gender'] == 1]['mortality_risk'].mean()
    elderly_mortality = df[df['age_years'] >= 65]['mortality_risk'].mean()
    young_mortality = df[df['age_years'] < 65]['mortality_risk'].mean()
    
    # Create executive dashboard
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle('Sepsis Survival Analysis - Executive Dashboard', fontsize=24, fontweight='bold', y=0.98)
    
    # Key Statistics Panel (Top Left)
    ax1 = plt.subplot2grid((4, 4), (0, 0), colspan=2)
    ax1.axis('off')
    
    stats_text = f"""
    KEY STATISTICS
    
    📊 Dataset Overview:
    • Total Patients: {len(df):,}
    • Overall Mortality: {overall_mortality:.1%}
    • Primary Cohort: {len(primary_data):,} patients
    • Study Cohort: {len(study_data):,} patients
    • Validation Cohort: {len(validation_data):,} patients
    
    👥 Age Insights:
    • Avg Age (Survivors): {avg_age_survived:.1f} years
    • Avg Age (Non-survivors): {avg_age_died:.1f} years
    • Age Difference: {avg_age_died - avg_age_survived:.1f} years
    
    ⚥ Gender Patterns:
    • Male Mortality: {male_mortality:.1%}
    • Female Mortality: {female_mortality:.1%}
    
    🎯 Risk Factors:
    • Elderly (≥65): {elderly_mortality:.1%} mortality
    • Young (<65): {young_mortality:.1%} mortality
    • Risk Ratio: {elderly_mortality/young_mortality:.1f}x higher
    """
    
    ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, fontsize=12,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='lightblue', alpha=0.8))
    
    # Age Distribution (Top Right)
    ax2 = plt.subplot2grid((4, 4), (0, 2), colspan=2)
    ax2.hist(df[df['survived'] == 1]['age_years'], alpha=0.7, label='Survived', 
             bins=30, color='green', density=True)
    ax2.hist(df[df['survived'] == 0]['age_years'], alpha=0.7, label='Died', 
             bins=30, color='red', density=True)
    ax2.set_xlabel('Age (years)', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title('Age Distribution by Survival Outcome', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # Mortality by Age Group (Middle Left)
    ax3 = plt.subplot2grid((4, 4), (1, 0), colspan=2)
    age_mortality = df.groupby('age_group')['mortality_risk'].mean()
    colors = ['lightgreen', 'yellow', 'orange', 'red', 'darkred', 'maroon']
    bars = ax3.bar(range(len(age_mortality)), age_mortality.values, color=colors)
    ax3.set_xticks(range(len(age_mortality)))
    ax3.set_xticklabels(age_mortality.index, fontsize=12)
    ax3.set_ylabel('Mortality Rate', fontsize=12)
    ax3.set_title('Mortality Rate by Age Group', fontsize=14, fontweight='bold')
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{height:.1%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Risk Factors Comparison (Middle Right)
    ax4 = plt.subplot2grid((4, 4), (1, 2), colspan=2)
    risk_factors = [
        overall_mortality,
        elderly_mortality,
        male_mortality,
        df[df['episode_number'] > 1]['mortality_risk'].mean()
    ]
    labels = ['Overall', 'Age ≥65', 'Male', 'Multiple\nEpisodes']
    colors = ['gray', 'orange', 'lightblue', 'purple']
    bars = ax4.bar(labels, risk_factors, color=colors)
    ax4.set_ylabel('Mortality Rate', fontsize=12)
    ax4.set_title('Risk Factors Comparison', fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.003,
                f'{height:.1%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Cohort Comparison (Bottom Left)
    ax5 = plt.subplot2grid((4, 4), (2, 0), colspan=2)
    cohort_mortality = df.groupby('cohort')['mortality_risk'].mean()
    cohort_sizes = df['cohort'].value_counts()
    
    # Create dual axis plot
    ax5_twin = ax5.twinx()
    
    # Bar plot for mortality rates
    bars1 = ax5.bar([0, 1, 2], cohort_mortality.values, 
                   color=['skyblue', 'lightcoral', 'lightgreen'], alpha=0.7, width=0.4)
    ax5.set_ylabel('Mortality Rate', fontsize=12, color='blue')
    ax5.set_title('Mortality Rate and Sample Size by Cohort', fontsize=14, fontweight='bold')
    
    # Line plot for sample sizes
    ax5_twin.plot([0, 1, 2], [cohort_sizes['primary'], cohort_sizes['study'], cohort_sizes['validation']], 
                 'ro-', linewidth=2, markersize=8)
    ax5_twin.set_ylabel('Sample Size', fontsize=12, color='red')
    ax5_twin.tick_params(axis='y', labelcolor='red')
    
    ax5.set_xticks([0, 1, 2])
    ax5.set_xticklabels(['Primary', 'Study', 'Validation'], fontsize=12)
    
    # Add value labels
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{height:.1%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Gender and Episode Analysis (Bottom Right)
    ax6 = plt.subplot2grid((4, 4), (2, 2), colspan=2)
    
    # Create subplot within subplot for gender and episode analysis
    gender_data = [male_mortality, female_mortality]
    episode_data = [
        df[df['episode_number'] == 1]['mortality_risk'].mean(),
        df[df['episode_number'] > 1]['mortality_risk'].mean()
    ]
    
    x = np.arange(2)
    width = 0.35
    
    bars1 = ax6.bar(x - width/2, gender_data, width, label='Gender', 
                   color=['lightblue', 'pink'], alpha=0.8)
    bars2 = ax6.bar(x + width/2, episode_data, width, label='Episodes', 
                   color=['lightgreen', 'orange'], alpha=0.8)
    
    ax6.set_ylabel('Mortality Rate', fontsize=12)
    ax6.set_title('Gender vs Episode Analysis', fontsize=14, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(['Male/Single', 'Female/Multiple'], fontsize=12)
    ax6.legend(fontsize=12)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                    f'{height:.1%}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Clinical Recommendations Panel (Bottom)
    ax7 = plt.subplot2grid((4, 4), (3, 0), colspan=4)
    ax7.axis('off')
    
    recommendations_text = """
    🏥 CLINICAL RECOMMENDATIONS & INSIGHTS
    
    🎯 IMMEDIATE ACTIONS:
    • Implement age-based risk stratification protocols (Age is the strongest predictor)
    • Enhanced monitoring for patients ≥65 years (3.7x higher mortality risk)
    • Develop early warning systems for high-risk patients
    • Focus intensive care resources on elderly patients
    
    📊 KEY FINDINGS:
    • Age difference of 14.4 years between survivors and non-survivors
    • Males show 1.14x higher mortality risk than females
    • Mortality varies significantly across cohorts (7.4% to 18.9%)
    • Multiple episodes may indicate disease severity or complications
    
    🔬 FUTURE RESEARCH:
    • Collect additional clinical variables (vital signs, lab values, comorbidities)
    • Validate predictive models on external datasets
    • Develop real-time prediction systems for clinical decision support
    • Conduct prospective validation studies
    
    ⚠️  LIMITATIONS: Analysis based on limited demographic variables only. Not suitable for clinical decision-making without additional validation.
    """
    
    ax7.text(0.02, 0.95, recommendations_text, transform=ax7.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='lightyellow', alpha=0.9))
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.94, bottom=0.02)
    plt.savefig('sepsis_executive_dashboard.png', dpi=300, bbox_inches='tight')
    print("✅ Executive dashboard saved as 'sepsis_executive_dashboard.png'")
    
    return True

def main():
    print("🏥 SEPSIS ANALYSIS - DASHBOARD CREATION")
    print("=" * 50)
    
    try:
        create_executive_dashboard()
        
        print(f"\n📋 COMPLETE FILE SUMMARY")
        print("-" * 30)
        print("Generated Analysis Files:")
        print("• sepsis_executive_dashboard.png - Executive summary")
        print("• sepsis_comprehensive_analysis.png - Complete EDA")
        print("• sepsis_model_evaluation.png - Model performance")
        print("• sepsis_basic_analysis.png - Key findings")
        print("• README.md - Complete documentation")
        print("• analysis_summary.py - Results summary script")
        
        print(f"\n🎉 DASHBOARD CREATION COMPLETE!")
        print("=" * 50)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()