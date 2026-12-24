# Teaching a small model to be on call

I trained a 9B open model to find which service caused an outage. On 147 test incidents, 3 runs each, it named the right service in 89% of runs. Claude Opus 5.5 got 92%, and the newer Opus 5.6 got 98%. A run of my model costs about $0.0015 in GPU time. An Opus 5.6 run costs about $0.227 at API prices.

The training was not the biggest win, though. Fixing the tools the model used helped more.

## The test gave away the answer

When one service breaks, the services that depend on it start failing too. The on-call engineer gets an alert that says something like "the website is slow", then has to work back to the service that started it.

[RCAEval](https://github.com/phamquiluan/RCAEval) is a public set of recorded incidents for testing AI agents on this job. Each task tells the agent the exact second the fault began. With that, the agent can compare the data before and after that second and pick whatever changed most.

A real alert arrives minutes later and doesn't say when the trouble started. So I removed the start time, and found it was still there. In 268 of 270 incidents, the fault sits at the exact middle of the metrics file.

I rebuilt the incidents to look like a real page. An alert rule watches the website, and the agent gets the data from about 10 minutes before the alert to a minute or two after it. An automated check looks for anything that gives the start time away.

With my first set of tools, hiding the start cost every agent accuracy. Opus dropped 14 points and Claude Haiku dropped 22 (147 incidents, 1 run each).

## Fixing the tools beat training

Before training anything, I went through 256 failed runs on a separate set of development incidents and sorted them by what the agent had seen. One tool stood out, the one that ranks which metrics changed most.

Some metrics, such as Redis disk activity, sit almost flat and burst now and then. The tool gave those bursts huge scores, so they filled the top of the list and pushed the real fault down. When the real fault was in the top five, Haiku was right 97% of the time. When the list left it out completely, Haiku was right 21% of the time.

I changed the tool to compare each metric with its own normal swings, and made the trace summary catch slowdowns it had missed. I also added a step to the prompt that tells the agent to check its top suspect's own data before answering. Then I ran the same 147 test incidents again, 3 runs each:

| Model | Old tools and prompt | New tools and prompt |
|---|---|---|
| Claude Opus 5.5 | 83% | 92% |
| Claude Haiku 5.5 | 72% | 89% |
| Claude Sonnet 5.5 | 45% | 83% |
| Qwen3.5-9B, untrained | 48% | 77% |

The untrained 9B gained 29 points from this. Training later added 13.

## Training the 9B

Training had two stages, both on incidents kept apart from the test.

**Learning from examples.** Claude Haiku and Opus investigated the training incidents. I kept a run only if it named the right service and had looked at that service's own data first. The 9B learned from 411 of those runs, which took 34 minutes on one H200 GPU.

**Practicing with rewards.** The model then practiced on the 32 training incidents where its attempts scored differently. It tried each one 8 times at a go and was pushed toward the better attempts, a method called GRPO. A right answer earned nothing unless the model had looked at the evidence, so lucky guesses didn't pay. This took 13.4 GPU-hours.

The first GRPO test run barely learned. One sampling setting made the trainer misjudge how likely the model's own words were, and that shrank the learning signal about 150 times. No error appeared. I found it by reading the training numbers from a short test run before starting the long one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="training-dark.svg">
  <img src="training-light.svg" alt="How often the 9B named the right service. Normal alert: 77% before training, 85% after examples, 89% after rewards, against 92% for Claude Opus 5.5. Late alert: 57%, 69% and 80%, against 83% for Opus 5.5.">
</picture>

<sub>147 test incidents, 3 runs each.</sub>

The biggest gain came when the alert was late, 1 to 8 minutes after the fault. There the model has to work out for itself when things went wrong. It went from 57% to 80%.

## Where it falls short

I wrote down the comparisons and the pass mark before testing the trained models. The model passed on the full test. It missed on one part.

- **The new system.** One of the three demo systems, Train Ticket, was never used in training. The model improved there from 74% to 88%, but with 90 incidents the two margins of error touch, and my rule said they must not.
- **The type of fault.** It names the right service in 89% of runs, but gets the service and the type of fault both right in only 59%. Opus 5.5 gets 60% and Opus 5.6 gets 71%.
- **Recorded incidents only.** Everything here comes from three demo systems. It has not worked on a live one.

The gap to Opus 5.5 is about 2 points, and the margin of error runs from 6 points behind to 1 ahead. This test is too small to say the two are equal.

## Newer Claude models pulled ahead

I later ran Opus 5.6 and Sonnet 5.6 on the same 147 incidents, 3 runs each, with the comparisons written down first.

| Model | Right service | Cost per run |
|---|---|---|
| Claude Opus 5.6 | 98% | $0.227 |
| Claude Sonnet 5.6 | 95% | $0.126 |
| My trained 9B | 89% | $0.0015 |

My model is about 8 points behind Opus 5.6 (margin of error 5 to 12) and 5 behind Sonnet 5.6 (2 to 9). Both new models also look harder: a typical run makes 16 tool calls, against 9 for Opus 5.5 and 5 for Sonnet 5.5. I haven't run them on late alerts.

RCAEval is public, so I can't rule out that newer models saw some of it in training.

## Try it

The model runs in an app that investigates three times, checks the evidence, writes an incident note and waits for a person to approve it.

The trained model is on [Hugging Face](https://huggingface.co/abhishektuteja/onset-9b), and the [README](../README.md#run-the-trained-model) shows how to run it.

No GPU? You can try the investigation tools in Claude with one command. There, Claude does the investigating instead of my model. The [README](../README.md#try-it-in-claude) has it, and [PROJECT.md](../PROJECT.md) has the full results and how to run them.

<sub>Incidents from [RCAEval](https://doi.org/10.5281/zenodo.14590730) by Luan Pham, CC BY 4.0, changed by Onset. The 9B's cost assumes $3.50 per GPU-hour with 4 runs at once and leaves out start-up time.</sub>
