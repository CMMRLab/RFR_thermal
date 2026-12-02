# -*- coding: utf-8 -*-
"""
@author: Josh Kemppainen
Revision 1.0
December 1, 2026
Michigan Technological University
1400 Townsend Dr.
Houghton, MI 49931

    ****************************************************************
    * Requirements:                                                *
    *   python 3.7+                                                *
    *                                                              *
    * Dependencies:                                                *
    *   python matplotlib module:                                  *
    *    - pip3 install matplotlib (if pip manager is installed)   *
    *                                                              *
    *   python numpy module:                                       *
    *    - pip3 install numpy (if pip manager is installed)        *
    *                                                              *
    *   python scipy module:                                       *
    *    - pip3 install scipy (if pip manager is installed)        *
    ****************************************************************
    * Notes for Anaconda Spyder IDE users:                         *
    *   - If running this from the Anaconda Spyder IDE, before     *
    *     running you will have to turn on the interactive plot    *
    *     if you want the interactive plot to pop-up. You may do   *
    *     this by executing the following command in the console:  *
    *        %matplotlib qt                                        *
    *     Then to turn back on the inline plotting, where the plots*
    *     will appear in the Plots tab execute the following       *
    *     command in the console:                                  *
    *        %matplotlib inline                                    *
    ****************************************************************
    
    DISCLAIMER: This code was partially written using ChatGPT (directed
                by Josh Kemppainen)
"""
##############################
# Import Necessary Libraries #
##############################
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from modules import rfr_thermal as rfr

plt.rcParams.update({'figure.max_open_warning': 0}) # Will suppress warnings about number of figures


# General plot settings
plt.close('all')
plt.rcParams.update({
    # Main text
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7,

    # Plot text
    'axes.labelsize': 7,
    'axes.titlesize': 7,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6,

    # Mathematical text
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',

    # Keep fonts editable when exported
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})


###############
# Data Inputs #
###############
logfile = Path('logfiles/synthetic_data.txt')
example_levels = [0, 1, 4]                 # percent of clean peak-to-peak volume
noise_levels = [0, .25, .5, 1, 2, 3, 4]
n_replicates = 30
seed = 20261202
seed = 12345678

######################
# RFR-thermal inputs #
######################
min_span, min_tg, max_tg = 30, None, None
weighting, peak_index = 'bpw*rww*rsw', 0

####################
# Filtering inputs #
####################
order, quadrant_mirror = 2, 'msr'
backend = 'project'  # 'project' uses full_rfr_thermal; 'scipy' reproduces the supplied preview

# Reference values and plot styling
tg_ref = 545.0
cte_ref = None  # optional pair of prescribed linear CTEs in K^-1
colors = ['#8a65a4', '#0097a7', '#af203e']
markers = ['p', 'v', '^']
methods = ('Raw', 'Butterworth')


def raw_fit(t, v):
    """Apply the synthetic script's FBF/BFB and probability-ranked KDE directly to v."""
    _, gb = rfr.rfr_multi_pass(t, v, sequence='FBF', min_span=min_span)
    g = rfr.linear_regression(t, v, *gb)
    x, y = rfr.window(t, v, xlo=max(gb))
    step = min_span/2
    first = (np.floor(max(gb)/step)+1)*step
    candidates = []
    for ic in np.arange(first, t[-1]+1.e-9, step):
        try:
            passes, rb = rfr.rfr_multi_pass(x, y, sequence='BFB', min_span=min_span, ic=ic)
        except ValueError:
            continue
        if len(passes) != 3:
            continue
        r = rfr.linear_regression(t, v, *rb)
        pt, intersects = rfr.line_intersection(g, r)
        if not intersects or not t[0] <= pt[0] <= t[-1]:
            continue
        if (min_tg is not None and pt[0]<min_tg) or (max_tg is not None and pt[0]>max_tg):
            continue
        penalty = max(0, max(gb)-pt[0]) + max(0, pt[0]-min(rb))
        candidates.append((pt, rb, r, np.exp(-penalty/(min_span/4))))
    if not candidates:
        raise ValueError('No in-range candidate intersection')
    tgs = np.array([p[0] for p, _, _, _ in candidates])
    widths = np.array([np.ptp(b) for _, b, _, _ in candidates])
    slopes = np.array([r[1] for _, _, r, _ in candidates])
    weights = np.array([w for _, _, _, w in candidates])
    kde = rfr.compute_gaussian_kde(t, tgs, step, peak_index, weighting, slopes, widths, weights, g[1])
    pt, rb, r, _ = candidates[np.argmin(abs(tgs-kde[-2]))]
    norm = 3*np.mean(v[(290<=t) & (t<=310)])
    return pt, g[1]/norm, r[1]/norm, gb, np.polyval(g[::-1],gb), rb, np.polyval(r[::-1],rb)


#############################
# Read log and analyze data #
#############################
if __name__ == "__main__":
    # Read the synthetic temperature-volume curve
    #--------------------------------------------
    t, clean = np.loadtxt(logfile,skiprows=1,unpack=True)
    clean = clean*2.5e5
    if t[0]>t[-1]:
        t,clean=t[::-1],clean[::-1]
    if not np.allclose(np.diff(t), t[1]-t[0]) or t[1]<=t[0]:
        raise ValueError('Expected a uniformly spaced temperature ramp')

    # Fix the cutoff at the clean curve's mean-power crossing
    #-------------------------------------------------------
    shifted = clean-clean[np.argmin(abs(clean))]
    if backend == 'project':
        from modules import signals
        freq, power = signals.compute_PSD(t, shifted)
        wn = freq[np.flatnonzero(power < np.mean(power))[0]]
    elif backend == 'scipy':
        from scipy.signal import periodogram, butter, sosfiltfilt
        freq, power = periodogram(shifted, fs=2, detrend=False)
        wn = freq[np.flatnonzero((freq>0) & (power<np.mean(power)))[0]]
        sos = butter(order, wn, output='sos')
    else:
        raise ValueError('Unknown backend')

    # Compute the CTE references in the prescribed linear regions
    refs = cte_ref
    if refs is None:
        slopes = [rfr.linear_regression(t,clean,lo,hi)[1] for lo,hi in [(200,400),(625,725)]]
        refs = np.array(slopes)/(3*np.mean(clean[(290<=t)&(t<=310)]))

    # Sweep noise levels and analyze paired raw and Butterworth fits
    #---------------------------------------------------------------
    draws = np.random.default_rng(seed).standard_normal((n_replicates,len(t)))
    rows, examples = [], {}
    for level in sorted(set(noise_levels)|set(example_levels)):
        for rep, draw in enumerate(draws[:1] if level==0 else draws,1):
            raw = clean + np.ptp(clean)*level/100*draw
            for method in methods:
                curve = raw
                error = ''
                try:
                    if method=='Raw':
                        fit = raw_fit(t,raw)
                    else:
                        if backend == 'project':
                            # Filter separately for display only. The wrapper filters its own input.
                            if rep == 1 and level in example_levels:
                                curve, _ = signals.butter_lowpass_filter(t, raw, wn, order, quadrant_mirror)

                            rfr_out = rfr.full_rfr_thermal(t, raw, wn, order, quadrant_mirror,
                                                           min_span, min_tg, max_tg, weighting, peak_index,
                                                           plot_orientation='', output_style='advanced')
                            if len(rfr_out) != 9:
                                raise RuntimeError('Expected nine outputs from full_rfr_thermal in advanced mode')
                            (tg, glassy_cte, rubbery_cte, glassy_bounds, glassy_volume,
                             rubbery_bounds, rubbery_volume, temp, tg_kde) = rfr_out
                            fit = (tg, glassy_cte, rubbery_cte, glassy_bounds, glassy_volume,
                                   rubbery_bounds, rubbery_volume)
                        else:
                            padlen = min(raw.size - 1, int(np.ceil(3 / wn)))
                            curve = sosfiltfilt(sos, raw, padtype='odd', padlen=padlen)
                            fit = raw_fit(t, curve)
                    vals = [fit[0][0],fit[1],fit[2]]
                    if not np.all(np.isfinite(vals)):
                        raise ValueError('Nonfinite property')
                except (ValueError, IndexError, np.linalg.LinAlgError) as exc:
                    if 'values to unpack' in str(exc):
                        raise
                    error, fit, vals = str(exc) or type(exc).__name__, None, [np.nan]*3
                rows.append(dict(noise_pct=level,rep=rep,method=method,backend=backend,
                                 wn=wn if method!='Raw' else '',Tg_K=vals[0],glassy_CTE=vals[1],
                                 rubbery_CTE=vals[2],error=error))
                if rep==1 and level in example_levels:
                    examples[level,method] = raw,curve,fit
    prefix = f'synthetic_noise_butterworth_{backend}'
    # with open(prefix+'.csv','w',newline='') as f:
    #     writer = csv.DictWriter(f,fieldnames=rows[0])
    #     writer.writeheader()
    #     writer.writerows(rows)

    #------------------#
    # Plot the results #
    #------------------#
    # General plot settings
    fs = 13                      # Base font size in points
    ms = 8.0                      # Base marker size in points
    lw = 2.5                      # Base line width in points
    plot_dim = 4                  # Nominal subplot dimension in inches
    legend_fs_scale = 0.95        # Legend font size relative to fs
    label_rel_pos = (0.02, 0.98)  # Panel label position in axes coordinates

    plt.rcParams.update({
        'font.size': fs,
        'axes.labelsize': fs,
        'axes.titlesize': fs,
        'xtick.labelsize': 0.9 * fs,
        'ytick.labelsize': 0.9 * fs,
        'legend.fontsize': legend_fs_scale * fs,
        'axes.linewidth': 0.45 * lw,
        'lines.linewidth': lw,
        'lines.markersize': ms,
        'lines.markeredgewidth': 0.35 * lw,
    })

    # Plot raw and filtered examples on shared axes
    #-----------------------------------------------
    refs = [tg_ref, *refs]
    n = len(example_levels)
    fig = plt.figure(figsize=(n * plot_dim, 2.65 * plot_dim), layout='constrained')
    grid = fig.add_gridspec(3,n,height_ratios=[1,1,1.14])
    first = None
    for i, method in enumerate(methods):
        for j, level in enumerate(example_levels):
            ax = fig.add_subplot(grid[i,j],sharex=first,sharey=first)
            if first is None:
                first = ax
            raw, curve, fit = examples[level,method]
            ax.plot(t, raw, '.', ms=0.4*ms, color='0.73', rasterized=True)
            if method == 'Butterworth':
                ax.plot(t, curve, color='#8881b0', lw=0.65*lw)
            ax.axvline(tg_ref, color='0.48', lw=0.35*lw, ls=':')
            if fit is None:
                label = 'No fit returned'
            else:
                pt, _, _, gb, gv, rb, rv = fit
                for bounds, vals, color in [(gb,gv,colors[1]), (rb,rv,colors[2])]:
                    ax.axvspan(min(bounds), max(bounds), color=color, alpha=.07, lw=0)
                    ax.plot(bounds, vals, color=color, lw=lw, marker='|', ms=1.2*ms)
                    nearest = np.argmin(abs(np.asarray(bounds)-pt[0]))
                    ax.plot([bounds[nearest],pt[0]], [vals[nearest],pt[1]], '--', lw=0.4*lw, color='0.22')
                ax.plot(*pt, 'p', mec='k', mfc=colors[0], ms=1.35*ms)
                label = fr'$T_g$ = {pt[0]:.1f} K'
            ax.text(.97,.06,label,transform=ax.transAxes,ha='right',fontsize=0.8*fs,
                    bbox=dict(fc='white', ec='.84', boxstyle='round,pad=.24'))
            panel_label = f'({chr(97+i*n+j)}) - {method} · {level:g}% noise'
            ax.text(*label_rel_pos, panel_label, transform=ax.transAxes,
                    ha='left', va='top', fontsize=fs, weight='bold')
            ax.set_xlabel('Temperature (K)')
            if j==0:
                ax.set_ylabel(r'Volume ($\mathrm{\AA}^3$)')

    # Shared legend for the two rows of example fits
    top_handles = [
        Line2D([],[],color='0.73',ls='',marker='.',ms=0.4*ms,label='Synthetic samples'),
        Line2D([],[],color='#8881b0',lw=0.65*lw,label='Filtered curve'),
        Line2D([],[],color=colors[1],marker='|',lw=lw,ms=1.2*ms,label='Glassy region'),
        Line2D([],[],color=colors[2],marker='|',lw=lw,ms=1.2*ms,label='Rubbery region'),
        Line2D([],[],ls='',marker='p',mec='black',color=colors[0],ms=1.35*ms,label=r'Selected $T_g$'),
        Line2D([],[],ls=':',color='.48',lw=0.35*lw,label=f'Reference ({tg_ref:g} K)')]
    fig.legend(handles=top_handles,loc='outside upper center',ncol=6,fontsize=legend_fs_scale*fs)

    # Plot the summary panel across the full width of the figure
    #------------------------------------------------------------
    a = fig.add_subplot(grid[2,:])
    b = a.twinx()
    keys = ['Tg_K','glassy_CTE','rubbery_CTE']
    names = [r'$T_g$', 'Glassy CTE', 'Rubbery CTE']
    legend = []
    for k,(axis,key,name,col,marker,ref) in enumerate(zip([a,b,b], keys,names,colors,markers,refs)):
        scale = 1 if k==0 else 1e6
        axis.axhline(ref*scale, color=col, ls=':', lw=0.45*lw, alpha=.8)
        for method,ls,face in [('Raw','--','white'),('Butterworth','-',col)]:
            means, devs = [], []
            for level in noise_levels:
                vals = [r[key]*scale for r in rows if r['method']==method and r['noise_pct']==level and not r['error']]
                means.append(np.mean(vals) if vals else np.nan)
                devs.append(np.std(vals,ddof=1) if len(vals)>1 else np.nan)
            axis.errorbar(noise_levels,means,yerr=devs,color=col,ls=ls,marker=marker,ms=ms,
                          mfc=face,mec='black',mew=0.32*lw,lw=0.65*lw,capsize=ms/3,elinewidth=0.35*lw)
        legend.append(Line2D([],[],ls='',marker=marker,mec='black',color=col,label=name))
    legend += [Line2D([],[],color='.25',ls=ls,lw=0.65*lw,label=name) for ls,name in
               [('--','Raw'),('-','Butterworth'),(':','Reference')]]
    panel_label = f'({chr(97+2*n)}) - Thermal property summary'
    a.text(*label_rel_pos, panel_label, transform=a.transAxes,
           ha='left', va='top', fontsize=fs, weight='bold')
    b.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,1.005),ncol=6,fontsize=legend_fs_scale*fs)
    a.set(xlabel='Noise standard deviation (% of clean volume range)',ylabel=r'$T_g$ (K)')
    a.yaxis.label.set_color(colors[0])
    a.tick_params(axis='y', colors=colors[0])
    b.set_ylabel(r'Linear CTE ($10^{-6}$ K$^{-1}$)')

    # Save the figure
    #fig.savefig(prefix+'.pdf')
    fig.savefig(prefix+'.jpeg',dpi=180)
    plt.show()
