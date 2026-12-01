# Reflection: Asad Mulani

**My role in the project.** I built the neural models: DeepSets, self-attention and attention + GRU, in `models.py`, written to a fixed interface and 25 acceptance tests so I could develop them without the private data. These networks form steps 1 to 4 of our final model. I also researched related work, presented the research questions, data, models and evaluation in the proposal, added extra model tests, and wrote the model documentation.

**What I expected vs what happened.** I expected the attention + GRU model to clearly win, since it reads every contract instead of one number. On its own it only tied with HAR and LightGBM. It became the best model only when it was built on HAR and learned HAR's mistakes. That taught me that a good idea needs the right setup to show its value.

**The hardest challenge.** I started with no finance background, so I first had to learn options, gamma and GEX from scratch. On the technical side, the hardest part was the edge cases: a snapshot with no contracts made the softmax return NaN, PyTorch's padding mask works the opposite way to ours, and garbage in padded slots had to have no effect at all. Each of these could have broken training silently, and the acceptance tests caught them early. Setting up the environment also took time: a pip-installed PyTorch clashed with LightGBM on the Mac, and the fix was a clean conda-forge build.

**What I learned.** Deep learning: how attention works on an unordered set, why masks and a count channel matter, how a GRU adds memory, and how learning a correction to a strong baseline can beat learning everything from scratch. Research practice: pre-registered tests and walk-forward evaluation make a result trustworthy, even a tie. Working with data: timestamps and leakage rules decide whether a model is honest. Teamwork: building against an interface, using branches and pull requests, and explaining a technical project in simple words.

**What surprised me.** The attention pooling ended up close to a plain average, and a network with no contracts at all did about as well as our plain model. The value of the option chain only appeared once the model corrected HAR.

**What I would do differently.** I would learn the domain basics earlier, test the models on a small sample of real data sooner, and commit my work in smaller steps.

**How this changes my approach going forward.** In future projects, I will read the specification and tests first, start from a strong simple baseline, and treat edge cases as part of the design, not an afterthought.
