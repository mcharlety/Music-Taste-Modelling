import matplotlib.pyplot as plt

def plot_check(result,title):
    names= ["concentration", "BUS", "WUS", "CTP"]
    fig=plt.figure(figsize=(4 * len(names),3))
    ax=fig.subplots(1,len(names))
    for i,name in enumerate(names):
        T_rep=result[f"{name}_rep"]                       # (n_kept,) replicated values
        T_obs=result[f"{name}_obs"]
        ax[i].hist(T_rep,bins=20)
        ax[i].axvline(T_obs,color='red')        
        ax[i].set_title(f"{name}, p_B = {result[f'{name}_pB']:.2f}")
    fig.suptitle(title)
    fig.tight_layout()
    return fig                   