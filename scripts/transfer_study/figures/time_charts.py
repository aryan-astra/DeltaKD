"""Two paired hardware scenarios with distinct batch-size scales."""
from chartstyle import TEAL, QUIET, INK, ORANGE, BLUE, axis, bars, sheet, finish
from figures.primary_charts import table


def main():
    ledger=table("time_comparison").set_index(["reference","batch"])
    fig=sheet("Runtime    /    Direct comparisons",
         "Batch size changes the speed advantage",
         "Each dot compares the reference time with DeltaKD-20 on the same development inputs. A ratio above one means DeltaKD-20 was faster.")
    for j,(n,title) in enumerate(((1,"One pair"),(32,"Batch of 32 pairs"))):
        ax=fig.add_axes([.139+.461*j,.252,.307,.437])
        axis(ax,title,"x","Reference time / student time")
        ax.axvline(1,color=QUIET,lw=1,ls="dashed")
        ax.set_ylim(2.54,-.62)
        ax.set_yticks(range(3),["Teacher 1.7B","4B reference","NLI reference"])
        ax.set_xlim(0,ledger.xs(n,level="batch").reference_over_student_hi.max()*1.25)
        for i,k in enumerate(("teacher","large","nli")):
            row=ledger.loc[(k,n)]
            ratio=row.reference_over_student
            color=TEAL if ratio>1 else ORANGE
            bars(ax,i,ratio,row.reference_over_student_lo,row.reference_over_student_hi,color)
            ax.text(ratio,i-.157,f"{ratio:.2f}×",ha="center",va="bottom",color=color,weight="bold",
                    bbox=dict(facecolor="white",lw=0,pad=.5))
            ax.text(ratio,i+.15,f"{row.reference_ms:,.1f} / {row.student_ms:,.1f} ms",
                    ha="center",va="top",size=9.5,color=INK,bbox=dict(facecolor="white",lw=0,pad=.4))
    finish(fig,"runtime",
       "One Colab T4, 144 calls per model in each comparison. Intervals resample rounds and length groups. The two charts have different horizontal scales.",
       "The student runs once. The references batch two prompts or directions together. Timings exclude tokenization and loading. Values show mean times.")


if __name__=="__main__":
    main()
