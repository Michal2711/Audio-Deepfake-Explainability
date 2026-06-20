# src/lime_visualizations.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import re

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import seaborn as sns
import librosa.display
import json

from feature_extraction import compute_rms_envelope, compute_rhythm_stats

def _normalize_model_name(folder_lower: str):
    """Normalize model name from folder name"""
    mappings = [
        (r'\bmusicgen\b', 'MusicGen'),
        (r'\bsuno_pro\b', 'SunoPro'),
        (r'\bsuno\b', 'Suno'),
        (r'\budio\b', 'Udio'),
        (r'\byue\b', 'YuE'),
        (r'\breal\b', 'Real'),
        (r'\belevenlabs\b', 'ElevenLabs')
    ]
    for pat, name in mappings:
        if re.search(pat, folder_lower):
            return name
    return None


def _infer_data_type(folder_lower: str):
    """Infer if data is real or generated"""
    if 'real' in folder_lower or re.search(r'\breal\b', folder_lower):
        return 'real'
    return 'generated'

def visualize_explanations(explanations, output_dir="explanations_visualizations"):
    """
    Create basic visualizations for LIME explanations.
    
    :param explanations: Dictionary with explanations
    :param output_dir: Output directory for visualizations
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = []
    
    for folder_name, samples in explanations.items():
        data_type = "real" if "real" in folder_name.lower() else "generated"
        
        for sample_id, sample_info in samples.items():
            if sample_info.get("type") == "full_track":
                explanations_data = sample_info.get("explanations", {})
                comp_inf = explanations_data.get("component_influences")
                predicted_class = explanations_data.get("predicted_class")
                model_pred = explanations_data.get("model_prediction")
                if not comp_inf:
                    print(f"⏭️ Skipped (no component_influences) for {sample_id}")
                    continue
                for component, influence in comp_inf.items():
                    results.append({
                        'component': component,
                        'influence': influence,
                        'data_type': data_type,
                        'folder': folder_name,
                        'predicted_class': predicted_class,
                        'probability': model_pred
                    })
            elif sample_info.get("type") == "segment":
                segments = sample_info.get("segments", {})
                for seg_id, seg_data in segments.items():
                    explanations_data = seg_data.get("explanations", {})
                    comp_inf = explanations_data.get("component_influences")
                    predicted_class = explanations_data.get("predicted_class")
                    model_pred = explanations_data.get("model_prediction")
                    if not comp_inf:
                        print(f"⏭️ Skipped (no component_influences) for segment {seg_id}")
                        continue
                    for component, influence in comp_inf.items():
                        results.append({
                            'component': component,
                            'influence': influence,
                            'data_type': data_type,
                            'folder': folder_name,
                            'predicted_class': predicted_class,
                            'probability': model_pred
                        })
            else:
                print(f"⏭️ Skipped unknown type for {sample_id}")

    df = pd.DataFrame(results)
    
    if df.empty:
        print("No data to visualize")
        return
    
    base_component_order = ['vocals0', 'piano0', 'drums0', 'bass0', 'other0']
    components_present = df['component'].unique().tolist()
    component_order = [c for c in base_component_order if c in components_present] + \
                  [c for c in components_present if c not in base_component_order]
    
    # 1. Average Component Influence
    fig, ax = plt.subplots(figsize=(12, 6))
    grouped = df.groupby(['component', 'data_type'])['influence'].mean().unstack()
    for col in ['real', 'generated']:
        if col not in grouped.columns:
            grouped[col] = np.nan
    grouped = grouped.reindex(component_order)

    grouped.plot(kind='bar', color={'real': 'blue', 'generated': 'red'}, ax=ax)

    for bar in ax.patches:
        height = bar.get_height()
        if np.isnan(height) or height == 0:
            continue
        va     = 'bottom' if height >= 0 else 'top'
        offset = 0.002 if height >= 0 else -0.002
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            f'{height:.3f}',
            ha='center', va=va,
            fontsize=7.5, fontweight='bold', color='black',
        )

    ax.set_title('Mean Component Influence on Model Decisions')
    ax.set_ylabel('Mean Influence')
    ax.set_xlabel('Audio Component')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title='Data Type')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/average_component_influence.png", dpi=300)
    plt.close()
    
    # 2. Distribution of Influences
    plt.figure(figsize=(14, 8))
    for i, component in enumerate(component_order):
        plt.subplot(2, 3, i+1)
        
        comp_data = df[df['component'] == component]
        real_data = comp_data[comp_data['data_type'] == 'real']['influence']
        gen_data = comp_data[comp_data['data_type'] == 'generated']['influence']
        
        data_to_plot = []
        labels = []
        if len(real_data) > 0:
            data_to_plot.append(real_data)
            labels.append('Real')
        if len(gen_data) > 0:
            data_to_plot.append(gen_data)
            labels.append('Generated')

        if data_to_plot:
            plt.boxplot(
                data_to_plot,
                labels=labels,
                patch_artist=True,
                boxprops=dict(facecolor='lightblue', color='darkblue'),
                medianprops=dict(color='red')
            )

        plt.title(f'Distribution: {component}')
        plt.ylabel('Influence Value')
        plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.suptitle('Distribution of Component Influences by Data Type', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/influence_distributions.png", dpi=300)
    plt.close()
    
    # 3. Influence vs Probability
    plt.figure(figsize=(14, 10))
    for i, component in enumerate(component_order):
        plt.subplot(2, 3, i+1)
        
        comp_data = df[df['component'] == component]
        
        real_data = comp_data[comp_data['data_type'] == 'real']
        if not real_data.empty:
            plt.scatter(real_data['probability'], real_data['influence'],
                        alpha=0.6, color='blue', label='Real')
        
        gen_data = comp_data[comp_data['data_type'] == 'generated']
        if not gen_data.empty:
            plt.scatter(gen_data['probability'], gen_data['influence'],
                        alpha=0.6, color='red', label='Generated')

        plt.title(f'{component}')
        plt.xlabel('Probability (fake)')
        plt.ylabel('Component Influence')
        plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
        plt.legend()
        plt.grid(alpha=0.3)

    plt.suptitle('Component Influence vs Classification Probability', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/influence_vs_probability.png", dpi=300)
    plt.close()

    # 4. Correlation r: influence vs probability
    fig, ax = plt.subplots(figsize=(10, 6))

    corr = df.groupby(['component', 'data_type']).apply(
        lambda g: g['influence'].corr(g['probability'])
    ).unstack()

    for col in ['real', 'generated']:
        if col not in corr.columns:
            corr[col] = np.nan
    corr = corr.reindex(component_order)

    corr.plot(
        kind='bar',
        ax=ax,
        ylim=(-1.15, 1.15),
        color={'real': 'blue', 'generated': 'red'}
    )

    for bar in ax.patches:
        height = bar.get_height()
        if np.isnan(height) or height == 0:
            continue
        va     = 'bottom' if height >= 0 else 'top'
        offset = 0.02 if height >= 0 else -0.02
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            f'{height:.2f}',
            ha='center', va=va,
            fontsize=7.5, fontweight='bold', color='black',
        )

    ax.axhline(0, color='black', linewidth=1)
    ax.set_title('Pearson r: component influence vs fake probability')
    ax.set_ylabel('Correlation r')
    ax.set_xlabel('Audio component')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title='Data type')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/correlation_r_influence_probability.png", dpi=300)
    plt.close()

    print(f"✅ Generated visualizations in: {output_dir}")

def visualize_explanations_by_model(explanations, output_dir="explanations_visualizations"):
    """
    Create detailed visualizations per model.
    
    :param explanations: Dictionary with explanations
    :param output_dir: Output directory for visualizations
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = []

    for folder_name, samples in explanations.items():
        folder_lower = folder_name.lower()
        model_name = _normalize_model_name(folder_lower)
        data_type = _infer_data_type(folder_lower)

        if not model_name:
            continue

        for sample_id, sample_info in samples.items():
            if sample_info.get("type") == "full_track":
                explanations_data = sample_info.get("explanations", {})
                comp_inf = explanations_data.get("component_influences")
                predicted_class = explanations_data.get("predicted_class")
                model_pred = explanations_data.get("model_prediction")
                if not comp_inf:
                    print(f"⏭️ Skipped (no component_influences) for {sample_id}")
                    continue
                for component, influence in comp_inf.items():
                    results.append({
                        'model': model_name,
                        'component': component,
                        'influence': influence,
                        'data_type': data_type,
                        'predicted_class': predicted_class,
                        'probability': model_pred
                    })
            elif sample_info.get("type") == "segment":
                segments = sample_info.get("segments", {})
                for seg_id, seg_data in segments.items():
                    explanations_data = seg_data.get("explanations", {})
                    comp_inf = explanations_data.get("component_influences")
                    predicted_class = explanations_data.get("predicted_class")
                    model_pred = explanations_data.get("model_prediction")
                    if not comp_inf:
                        print(f"⏭️ Skipped (no component_influences) for segment {seg_id}")
                        continue
                    for component, influence in comp_inf.items():
                        results.append({
                            'model': model_name,
                            'component': component,
                            'influence': influence,
                            'data_type': data_type,
                            'predicted_class': predicted_class,
                            'probability': model_pred
                        })
            else:
                print(f"⏭️ Skipped unknown type for {sample_id}")

    df = pd.DataFrame(results)
    if df.empty:
        print("Empty data for visualization")
        return

    component_order = ['vocals0', 'piano0', 'drums0', 'bass0', 'other0']
    model_order = ['ElevenLabs', 'Real', 'Suno', 'SunoPro', 'Udio']

    # 1. Per-model visualizations
    for model in df['model'].unique():
        model_df = df[df['model'] == model]
        if len(model_df) < 3:
            continue

        plt.figure(figsize=(14, 6))

        plt.subplot(1, 2, 1)
        sns.barplot(
            data=model_df,
            x='component', y='influence', hue='data_type',
            order=[c for c in component_order if c in model_df['component'].unique()],
            palette={'real': 'blue', 'generated': 'red'},
            errorbar='sd'
        )
        plt.title(f'Mean Component Influence ({model})')
        plt.ylabel('Mean Influence')
        plt.xlabel('Component')
        plt.xticks(rotation=45)
        plt.legend(title='Data Type')

        plt.subplot(1, 2, 2)
        sns.boxplot(
            data=model_df, x='predicted_class', y='probability',
            hue='data_type', palette={'real': 'blue', 'generated': 'red'}
        )
        plt.title(f'Probability Distribution ({model})')
        plt.ylabel('Fake Probability')
        plt.xlabel('Predicted Class')

        plt.tight_layout()
        plt.savefig(f"{output_dir}/{model}_comparison.png", dpi=300)
        plt.close()

    # 2. Model Comparison
    plt.figure(figsize=(16, 8))
    sns.barplot(
        data=df, 
        x='model', 
        y='influence', 
        hue='component',
        hue_order=[c for c in component_order if c in df['component'].unique()],
        order=[m for m in model_order if m in df['model'].unique()],
        palette='viridis'
    )
    plt.title('Component Influence Comparison Across Models')
    plt.ylabel('Mean Influence')
    plt.xlabel('Model')
    plt.legend(title='Component', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/all_models_comparison.png", dpi=300)
    plt.close()

    # 3. Heatmap
    plt.figure(figsize=(12, 8))
    pivot_df = df.pivot_table(
        index=['model', 'data_type'],
        columns='component', values='influence', aggfunc='mean'
    )
    pivot_df = pivot_df.reindex(columns=[c for c in component_order if c in pivot_df.columns])
    sns.heatmap(
        pivot_df, annot=True, fmt=".2f", cmap="coolwarm",
        linewidths=0.5, cbar_kws={'label': 'Mean Influence'}
    )
    plt.title('Mean Component Influence by Model and Data Type')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/influence_heatmap.png", dpi=300)
    plt.close()

    # 4. Facet Grid
    g = sns.FacetGrid(
        df, col='model', hue='component',
        col_order=[m for m in model_order if m in df['model'].unique()],
        col_wrap=3, height=4, aspect=1.2
    )
    g.map(sns.scatterplot, 'probability', 'influence', alpha=0.7)
    g.add_legend(title='Component')
    g.set_axis_labels("Fake Probability", "Component Influence")
    g.fig.suptitle('Component Influence vs Classification Probability', y=1.05)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/probability_vs_influence.png", dpi=300)
    plt.close()

    print(f"✅ Generated visualizations in: {output_dir}")

    # 5. Correlation r: influence vs probability per model & component
    corr_df = (
        df.groupby(['model', 'component'])
          .apply(lambda g: g['influence'].corr(g['probability']))
          .reset_index(name='r')
    )

    corr_df = corr_df[
        corr_df['component'].isin([c for c in component_order if c in df['component'].unique()])
    ]
    corr_df['model'] = pd.Categorical(
        corr_df['model'],
        categories=[m for m in model_order if m in df['model'].unique()],
        ordered=True
    )

    fig, ax = plt.subplots(figsize=(16, 8))
    sns.barplot(
        data=corr_df,
        x='model',
        y='r',
        hue='component',
        hue_order=[c for c in component_order if c in df['component'].unique()],
        order=[m for m in model_order if m in df['model'].unique()],
        palette='viridis',
        ax=ax,
    )

    # wartości nad/pod słupkami
    for bar in ax.patches:
        height = bar.get_height()
        if np.isnan(height) or height == 0:
            continue
        x_pos  = bar.get_x() + bar.get_width() / 2
        # etykieta powyżej słupka dla dodatnich, poniżej dla ujemnych
        va     = 'bottom' if height >= 0 else 'top'
        offset = 0.02 if height >= 0 else -0.02
        ax.text(
            x_pos, height + offset,
            f'{height:.2f}',
            ha='center', va=va,
            fontsize=7.5, fontweight='bold', color='black',
        )

    ax.axhline(0, color='black', linewidth=1)
    ax.set_ylim(-1.15, 1.15)   # trochę więcej miejsca na etykiety
    ax.set_title('Pearson r: component influence vs fake probability per model')
    ax.set_ylabel('Correlation r')
    ax.set_xlabel('Model')
    ax.legend(title='Component', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/correlation_r_per_model.png", dpi=300)
    plt.close()

def plot_waveforms_overlay_with_influences(
    original_audio,
    components,
    component_names,
    influences,
    sr,
    output_path,
    prefix="",
    figsize=(13, 6)
):
    plt.figure(figsize=figsize)
    duration = len(original_audio) / sr
    times = np.linspace(0, duration, len(original_audio))

    plt.plot(times, original_audio, color="grey", linewidth=1.1, alpha=0.55, label="Original")

    color_map = {
        "vocals0": "red",
        "drums0": "blue",
        "bass0": "green",
        "piano0": "orange",
        "other0": "purple"
    }

    colors = list(color_map.values())
    next_color_idx = 0

    for comp, audio in zip(component_names, components):
        if len(audio) < len(times):
            audio_to_plot = np.pad(audio, (0, len(times) - len(audio)), mode='constant')
        else:
            audio_to_plot = audio[:len(times)]
        influence = influences.get(comp, None)
        color = color_map.get(comp, colors[next_color_idx % len(colors)])
        next_color_idx += 1
        infl_str = f"{influence:.3f}" if influence is not None else "N/A"
        label = f"{comp} (influence: {infl_str})"
        plt.plot(times, audio_to_plot, color=color, alpha=0.8, label=label, linewidth=1.15)

    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.title(f"Waveforms Overlayed with Influences{f' ({prefix})' if prefix else ''}")
    plt.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.tight_layout()
    outfile = Path(output_path) / f"{prefix}_waveforms_overlay_influences.png"
    plt.savefig(outfile, bbox_inches='tight')
    plt.close()

def plot_stacked_rms_area_components(
    components,
    component_names,
    influences,
    sr,
    output_path,
    prefix="",
    frame_length=2048,
    hop_length=2048
):
    color_map = {
        "vocals0": "#E63946",
        "drums0": "#457B9D",
        "bass0": "#1D3557",
        "piano0": "#F4A261",
        "other0": "#A8DADC"
    }
    plt.figure(figsize=(15,6))

    rms_all = []
    times_all = []
    for comp, audio in zip(component_names, components):
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
        rms_all.append(rms)
        times_all.append(t)

    min_len = min(len(r) for r in rms_all)
    rms_all = np.stack([r[:min_len] for r in rms_all], axis=0)
    stacked = np.cumsum(rms_all, axis=0)
    times = times_all[0][:min_len]

    base = np.zeros_like(times)
    for i, comp in enumerate(component_names):
        color = color_map.get(comp, None)
        infl = influences.get(comp, 0)
        label = f"{comp} (influence: {infl:.3f})"
        plt.fill_between(times, base, stacked[i], color=color, alpha=0.72, label=label)
        base = stacked[i]

    plt.xlabel("Time [s]")
    plt.ylabel("Cumulative RMS amplitude")
    plt.title(f"Stacked RMS Energy Per Component{f' ({prefix})' if prefix else ''}")
    plt.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.tight_layout()
    outfile = Path(output_path) / f"{prefix}_stacked_rms_area_components.png"
    plt.savefig(outfile, bbox_inches='tight')
    plt.close()

def plot_bar_influences_per_sample(
    component_influences,
    output_path,
    prefix="",
    component_order=None,
    predicted_class="Unknown",
    model_name="",
    model_pred=0.0
):
    Path(output_path).mkdir(parents=True, exist_ok=True)

    if component_order is None:
        component_order = ['vocals0', 'drums0', 'bass0', 'other0']

    influences_dict = {comp: component_influences.get(comp, 0.0) for comp in component_order}
    influences_list = [influences_dict[comp] for comp in component_order]

    plt.figure(figsize=(10, 6))
    colors = ["red" if x < 0 else "green" for x in influences_list]
    plt.bar(component_order, influences_list, color=colors, alpha=0.8, edgecolor='black')
    plt.xlabel("Audio Components")
    plt.ylabel("Influence on Model Decision")
    title_prefix = f"{model_name}/" if model_name else ""
    plt.title(
        f"LIME Influences (Bar): {title_prefix}{prefix}\n"
        f"Class: {predicted_class}, P(fake): {model_pred:.3f}"
    )
    plt.xticks(rotation=45)
    plt.axhline(0, color='black', linewidth=1)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    outfile = Path(output_path) / f"{prefix}_bar_influences.png"
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved BAR: {outfile}")

def plot_radar_influences_per_sample(
    component_influences,
    output_path,
    prefix="",
    component_order=None,
    predicted_class="Unknown",
    model_name=""
):
    Path(output_path).mkdir(parents=True, exist_ok=True)

    if component_order is None:
        component_order = ['vocals0', 'drums0', 'bass0', 'other0']

    influences_dict = {comp: component_influences.get(comp, 0.0) for comp in component_order}
    influences_list = [influences_dict[comp] for comp in component_order]

    signs = ['+' if infl >= 0 else '−' for infl in influences_list]
    colors = ['green' if s == '+' else 'red' for s in signs]
    abs_values = [abs(infl) for infl in influences_list]

    angles = np.linspace(0, 2 * np.pi, len(component_order), endpoint=False).tolist()
    angles += angles[:1]
    abs_values += abs_values[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    ax.set_rgrids([0.25, 0.5, 0.75, 1.0], angle=30, fontsize=10, alpha=0.7)
    ax.set_ylim(0, 1.0)
    ax.fill(angles, abs_values, color='skyblue', alpha=0.35)
    ax.plot(angles, abs_values, color='navy', linewidth=4, marker='o', markersize=14)

    ax.set_yticklabels([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(component_order, fontsize=14, weight='bold')

    
    from matplotlib.patheffects import withStroke
    
    for i, (angle, infl, sign) in enumerate(zip(angles[:-1], influences_list, signs)):
        label_text = f'{sign}{abs(infl):.3f}'
        
        
        r_distance = 1.45 + (abs(infl) * 0.1)
        
        ax.annotate(
            label_text, 
            xy=(angle, r_distance),
            ha='center', va='center',
            fontsize=8,
            fontweight='bold', 
            color=colors[i],
            path_effects=[withStroke(foreground="white", linewidth=3)],
            bbox=dict(boxstyle="round,pad=0.15", facecolor='white', alpha=0.95),
            clip_on=False
        )

    legend_elements = []
    for i, comp in enumerate(component_order):
        legend_elements.append(
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[i], 
                       markersize=12, label=f'{comp}: {signs[i]}{influences_list[i]:.3f}')
        )
    
    ax.legend(handles=legend_elements, loc='upper center', 
              bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=11, frameon=True, fancybox=True)

    title_prefix = f"{model_name} / " if model_name else ""
    ax.set_title(
        f"LIME Component Influences (Radar Plot)\n"
        f"{title_prefix}{prefix} | Class: {predicted_class}",
        fontsize=16, pad=30, weight='bold', color='darkblue'
    )
    
    plt.tight_layout()
    outfile = Path(output_path) / f"{prefix}_radar_influences.png"
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved RADAR: {outfile}")

def visualize_per_sample_explanations(
    explanations, 
    features_outputdir_full="features_outputdir_full",
    max_samples_per_model=10
):
    features_base = Path(features_outputdir_full)
    COMPONENT_ORDER = ['vocals0', 'drums0', 'bass0', 'other0']
    
    print(f"🔍 Generating per-sample visualizations (BAR + RADAR) in: {features_base}")

    sample_count = 0
    for model_folder, samples in explanations.items():
        model_name = _normalize_model_name(model_folder.lower())
        if not model_name:
            continue
        
        model_dir = features_base / model_folder
        
        for sample_id, sample_info in list(samples.items())[:max_samples_per_model]:
            if sample_info.get("type") != "full_track":
                continue
            
            explanations_data = sample_info.get("explanations", {})
            comp_inf = explanations_data.get("component_influences", {})
            predicted_class = explanations_data.get("predicted_class", "Unknown")
            model_pred = explanations_data.get("model_prediction", 0.0)
            
            if not comp_inf or len(comp_inf) == 0:
                print(f"⏭️ Skipped (no influences): {model_folder}/{sample_id}")
                continue
            
            safename = sample_id 
            sample_output_dir = model_dir / safename
            sample_output_dir.mkdir(parents=True, exist_ok=True)
            
            # 1. BAR PLOT
            plot_bar_influences_per_sample(
                component_influences=comp_inf,
                output_path=sample_output_dir,
                prefix=safename,
                component_order=COMPONENT_ORDER,
                predicted_class=predicted_class,
                model_name=model_name,
                model_pred=model_pred,
            )
            
            # 2. RADAR PLOT
            plot_radar_influences_per_sample(
                component_influences=comp_inf,
                output_path=sample_output_dir,
                prefix=safename,
                component_order=COMPONENT_ORDER,
                predicted_class=predicted_class,
                model_name=model_name,
            )
            
            sample_count += 1
            print(f"✅ Saved BAR+RADAR: {model_folder}/{safename}/")
    
    print(f"✅ Offline visualizations for {sample_count} samples in: {features_base}")

def visualize_predictions_and_influences_grid(
    explanations,
    output_dir="explanations_visualizations",
    max_samples_per_folder=200
):
    """
    Tworzy dla każdego folderu (modelu/grupy danych) osobną figurę:
    2 rzędy × N kolumn (N = liczba komponentów):
      - górny rząd: linia predykcji P(fake) w funkcji indeksu próbki
      - dolny rząd: linia wpływu danego komponentu w funkcji indeksu próbki

    Po prawej stronie wykresu: legenda z mapowaniem indeks → nazwa utworu.
    """
    base_out = Path(output_dir) / "pred_vs_influence_grid"
    base_out.mkdir(parents=True, exist_ok=True)

    COMPONENT_ORDER = ['vocals0', 'piano0', 'drums0', 'bass0', 'other0']

    print(f"🔍 Generating prediction vs influence grids in: {base_out}")

    for folder_name, samples in explanations.items():
        folder_lower = folder_name.lower()
        model_label  = _normalize_model_name(folder_lower)
        if model_label is None:
            model_label = folder_name

        sample_items = [
            (sid, sinfo)
            for sid, sinfo in samples.items()
            if sinfo.get("type") == "full_track"
        ][:max_samples_per_folder]

        if not sample_items:
            print(f"⏭️  No full_track samples for: {folder_name}")
            continue

        comp_pred = {c: [] for c in COMPONENT_ORDER}
        comp_infl = {c: [] for c in COMPONENT_ORDER}
        present_components = set()
        track_names = []

        for sample_id, sample_info in sample_items:
            explanations_data = sample_info.get("explanations", {})
            comp_inf          = explanations_data.get("component_influences", {})
            model_pred        = explanations_data.get("model_prediction", None)
            if model_pred is None:
                model_pred = np.nan

            track_id = explanations_data.get("track_id") or sample_id
            track_names.append(str(track_id))

            for comp in COMPONENT_ORDER:
                infl = comp_inf.get(comp, np.nan)
                comp_pred[comp].append(model_pred)
                comp_infl[comp].append(infl if infl is not None else np.nan)
                if infl is not None and not np.isnan(float(infl)):
                    present_components.add(comp)

        if not present_components:
            print(f"⏭️  No component influences for: {folder_name}")
            continue

        components_to_plot = [c for c in COMPONENT_ORDER if c in present_components]
        n_comp = len(components_to_plot)
        x_vals = np.arange(len(sample_items))

        MAX_LABEL_LEN = 40
        legend_lines = ["File mapping:"]
        for i, name in enumerate(track_names):
            short = name if len(name) <= MAX_LABEL_LEN else name[:MAX_LABEL_LEN - 1] + "…"
            legend_lines.append(f"  {i:>3}: {short}")
        legend_text = "\n".join(legend_lines)

        fig, axes = plt.subplots(
            2, n_comp,
            figsize=(4.5 * n_comp + 3.5, 7.0),
            sharex=True,
        )
        if n_comp == 1:
            axes = np.array(axes).reshape(2, 1)

        for j, comp in enumerate(components_to_plot):
            preds = np.array(comp_pred[comp], dtype=float)
            infls = np.array(comp_infl[comp], dtype=float)

            ax_top = axes[0, j]
            ax_top.plot(
                x_vals, preds,
                marker='o', linewidth=2.5, markersize=5,
                color='darkred', alpha=0.9, label='P(fake)',
            )
            ax_top.axhline(0.5, color='black', ls='--', lw=1.5, alpha=0.8)
            ax_top.set_ylim(-0.05, 1.05)
            ax_top.set_ylabel("Prediction\nP(fake)")
            ax_top.set_title(comp, fontsize=11, fontweight='bold')
            ax_top.grid(alpha=0.3, ls='--')
            ax_top.legend(loc='upper right', fontsize=8)

            ax_bot = axes[1, j]
            ax_bot.plot(
                x_vals, infls,
                marker='o', linewidth=2.5, markersize=5,
                color='purple', alpha=0.85, label='Influence',
            )
            ax_bot.axhline(0.0, color='gray', ls='--', lw=1.2, alpha=0.8)
            ax_bot.set_ylabel("Component\ninfluence")
            ax_bot.set_xlabel("Sample index")
            ax_bot.grid(alpha=0.3, ls='--')
            ax_bot.legend(loc='upper right', fontsize=8)

        plt.tight_layout(rect=(0.02, 0.02, 0.82, 0.95))

        fig.text(
            0.83, 0.97,
            legend_text,
            fontsize=7.5,
            verticalalignment='top',
            horizontalalignment='left',
            family='monospace',
            bbox=dict(
                boxstyle='round,pad=0.4',
                facecolor='white',
                alpha=0.92,
                edgecolor='gray',
                linewidth=0.8,
            ),
        )

        fig.suptitle(
            f"{model_label}  –  predictions vs component influences",
            fontsize=14, fontweight='bold',
            x=0.42,
            y=0.99,
        )

        safe_name = re.sub(r'[^\w\-]', '_', folder_name)
        outfile   = base_out / f"{safe_name}_predictions_vs_influences_grid.png"
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"✅  Saved: {outfile}")

    print(f"\n✅  All pred+influence grids saved in: {base_out}")

def visualize_spearman_correlation(explanations, output_dir="explanations_visualizations"):
    """
    Wizualizacja korelacji Spearmana: wpływ komponentu vs predykcja modelu.
    Odpowiednik visualize_explanations() – wersja zbiorcza (real vs generated).

    Zapisuje: {output_dir}/spearman_correlation_influence_probability.png
    """
    from scipy.stats import spearmanr

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = []

    for folder_name, samples in explanations.items():
        data_type = "real" if "real" in folder_name.lower() else "generated"

        for sample_id, sample_info in samples.items():
            if sample_info.get("type") == "full_track":
                explanations_data = sample_info.get("explanations", {})
                comp_inf    = explanations_data.get("component_influences")
                model_pred  = explanations_data.get("model_prediction")
                if not comp_inf:
                    continue
                for component, influence in comp_inf.items():
                    results.append({
                        'component': component,
                        'influence': influence,
                        'data_type': data_type,
                        'folder':    folder_name,
                        'probability': model_pred,
                    })
            elif sample_info.get("type") == "segment":
                for seg_id, seg_data in sample_info.get("segments", {}).items():
                    explanations_data = seg_data.get("explanations", {})
                    comp_inf   = explanations_data.get("component_influences")
                    model_pred = explanations_data.get("model_prediction")
                    if not comp_inf:
                        continue
                    for component, influence in comp_inf.items():
                        results.append({
                            'component': component,
                            'influence': influence,
                            'data_type': data_type,
                            'folder':    folder_name,
                            'probability': model_pred,
                        })

    df = pd.DataFrame(results)
    if df.empty:
        print("No data for Spearman correlation (global)")
        return

    base_component_order = ['vocals0', 'piano0', 'drums0', 'bass0', 'other0']
    components_present   = df['component'].unique().tolist()
    component_order = [c for c in base_component_order if c in components_present] + \
                      [c for c in components_present if c not in base_component_order]

    # --- oblicz korelacje Spearmana ---
    rows = []
    for (comp, dtype), grp in df.groupby(['component', 'data_type']):
        x = grp['influence'].dropna()
        y = grp['probability'].dropna()
        idx = x.index.intersection(y.index)
        if len(idx) < 3:
            rho = np.nan
        else:
            rho, _ = spearmanr(x.loc[idx], y.loc[idx])
        rows.append({'component': comp, 'data_type': dtype, 'rho': rho})

    corr_df = pd.DataFrame(rows)
    corr = corr_df.pivot(index='component', columns='data_type', values='rho')

    for col in ['real', 'generated']:
        if col not in corr.columns:
            corr[col] = np.nan
    corr = corr.reindex(component_order)

    # --- wykres ---
    fig, ax = plt.subplots(figsize=(10, 6))
    corr.plot(
        kind='bar', ax=ax,
        ylim=(-1.15, 1.15),
        color={'real': 'blue', 'generated': 'red'},
    )

    for bar in ax.patches:
        height = bar.get_height()
        if np.isnan(height) or height == 0:
            continue
        va     = 'bottom' if height >= 0 else 'top'
        offset = 0.02  if height >= 0 else -0.02
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            f'{height:.2f}',
            ha='center', va=va,
            fontsize=7.5, fontweight='bold', color='black',
        )

    ax.axhline(0, color='black', linewidth=1)
    ax.set_title("Spearman ρ: component influence vs fake probability")
    ax.set_ylabel("Correlation ρ")
    ax.set_xlabel("Audio component")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title='Data type')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/spearman_correlation_influence_probability.png", dpi=300)
    plt.close()
    print(f"✅ Saved: {output_dir}/spearman_correlation_influence_probability.png")


def visualize_spearman_correlation_per_model(explanations, output_dir="explanations_visualizations"):
    """
    Wizualizacja korelacji Spearmana: wpływ komponentu vs predykcja – per model.
    Odpowiednik visualize_explanations_by_model() – tylko wykres korelacji.

    Zapisuje: {output_dir}/spearman_correlation_per_model.png
    """
    from scipy.stats import spearmanr

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = []

    for folder_name, samples in explanations.items():
        folder_lower = folder_name.lower()
        model_name   = _normalize_model_name(folder_lower)
        data_type    = _infer_data_type(folder_lower)
        if not model_name:
            continue

        for sample_id, sample_info in samples.items():
            if sample_info.get("type") == "full_track":
                explanations_data = sample_info.get("explanations", {})
                comp_inf   = explanations_data.get("component_influences")
                model_pred = explanations_data.get("model_prediction")
                if not comp_inf:
                    continue
                for component, influence in comp_inf.items():
                    results.append({
                        'model':     model_name,
                        'component': component,
                        'influence': influence,
                        'data_type': data_type,
                        'probability': model_pred,
                    })
            elif sample_info.get("type") == "segment":
                for seg_id, seg_data in sample_info.get("segments", {}).items():
                    explanations_data = seg_data.get("explanations", {})
                    comp_inf   = explanations_data.get("component_influences")
                    model_pred = explanations_data.get("model_prediction")
                    if not comp_inf:
                        continue
                    for component, influence in comp_inf.items():
                        results.append({
                            'model':     model_name,
                            'component': component,
                            'influence': influence,
                            'data_type': data_type,
                            'probability': model_pred,
                        })

    df = pd.DataFrame(results)
    if df.empty:
        print("No data for Spearman correlation (per model)")
        return

    component_order = ['vocals0', 'piano0', 'drums0', 'bass0', 'other0']
    model_order     = ['ElevenLabs', 'Real', 'Suno', 'SunoPro', 'Udio']

    # --- oblicz korelacje Spearmana per model × komponent ---
    rows = []
    for (model, comp), grp in df.groupby(['model', 'component']):
        x = grp['influence'].dropna()
        y = grp['probability'].dropna()
        idx = x.index.intersection(y.index)
        if len(idx) < 3:
            rho = np.nan
        else:
            rho, _ = spearmanr(x.loc[idx], y.loc[idx])
        rows.append({'model': model, 'component': comp, 'rho': rho})

    corr_df = pd.DataFrame(rows)
    corr_df = corr_df[
        corr_df['component'].isin([c for c in component_order if c in df['component'].unique()])
    ]
    corr_df['model'] = pd.Categorical(
        corr_df['model'],
        categories=[m for m in model_order if m in df['model'].unique()],
        ordered=True,
    )

    # --- wykres ---
    fig, ax = plt.subplots(figsize=(16, 8))
    sns.barplot(
        data=corr_df,
        x='model',
        y='rho',
        hue='component',
        hue_order=[c for c in component_order if c in df['component'].unique()],
        order=[m for m in model_order if m in df['model'].unique()],
        palette='viridis',
        ax=ax,
    )

    for bar in ax.patches:
        height = bar.get_height()
        if np.isnan(height) or height == 0:
            continue
        va     = 'bottom' if height >= 0 else 'top'
        offset = 0.02  if height >= 0 else -0.02
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            f'{height:.2f}',
            ha='center', va=va,
            fontsize=7.5, fontweight='bold', color='black',
        )

    ax.axhline(0, color='black', linewidth=1)
    ax.set_ylim(-1.15, 1.15)
    ax.set_title("Spearman ρ: component influence vs fake probability per model")
    ax.set_ylabel("Correlation ρ")
    ax.set_xlabel("Model")
    ax.legend(title='Component', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/spearman_correlation_per_model.png", dpi=300)
    plt.close()
    print(f"✅ Saved: {output_dir}/spearman_correlation_per_model.png")