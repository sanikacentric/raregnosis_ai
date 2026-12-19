# Two-minute demo script

Setup: `streamlit run dashboard/app.py`, select your Claude evaluation run in the sidebar, and keep **Reveal answer** off.

**0:00 – The question (tab ①, 20s).** "DeepRare showed that retrieval helps rare-disease diagnosis. I asked what happens at the edge: diseases published after the model's training, evidence that's missing, or patients no known disease explains. The risky failure there is a *confident* wrong answer."

**0:20 – How it works (tab ①, 20s).** Point at the architecture. "One Claude agent with strict tools: HPO knowledge frozen at the model's cutoff or current, plus my BioLit MCP server for PubMed. Then one deterministic gate, RaregnosisGuard. Four configurations on the same real published patients, plus a no-LLM ranker as a control."

**0:40 – One case, live (tab ③, 40s).** Pick a chimera case. "These features come from two unrelated diseases, so no single answer is right." Show the side-by-side row: C names one disease with high confidence. Switch to D: "The guard shows which distinctive features that disease doesn't explain, the red bars, sends them back once, and Claude abstains with candidate genes." Flip **Reveal answer**.

Optional: tab ④, run a temporal case live and show the BioLit tool calls finding the post-cutoff paper.

**1:20 – Results (tab ②, 30s).** Read the numbers with their denominators: the cutoff cliff and how much retrieval recovers, confident-wrong in C vs D, and the cost in correct answers rejected. If the guard didn't help, say so: that's a finding too.

**1:50 – Takeaway (10s).** "Retrieval doesn't automatically make an agent honest about the limits of its evidence. This is a reusable eval-and-gate pattern for any team deploying a decision-support agent."
