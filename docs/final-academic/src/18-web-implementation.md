# Web Implementation and Deployment

**The browser interface described in this chapter does not exist.** The directory that would
hold it, `app/`, is empty. This chapter states the design, the deployment constraints that
shaped it, and what remains to build, in that order and without implying otherwise.

That is the honest position, and it is stated first because a reader skimming a report should
not have to reach paragraph four to learn that a component is unbuilt.

## Why it is not built

Three reasons, in order of weight.

**There is nothing worth deploying yet.** Chapter 16 reports that the adapted model is not
measurably different from the frozen baseline. A web interface in front of it would serve
the frozen pretrained model with extra steps, and the project would be presenting a wrapper
around someone else's checkpoint as its own system.

**Inference costs 11 to 23 seconds per sentence on the only hardware available.** A web
interface with that latency needs a job queue, a progress channel and a timeout policy, which
is three times the work of the interface itself.

**The base checkpoint is CC-BY-NC-4.0.** A public deployment is a distribution question, and
the project's position is that it does not publish an artifact derived from a non-commercial
checkpoint without resolving what that permits.

## The design

@@tbl web-design | The specified browser interface. **PLANNED**; none of this is implemented.
| Element | Specification |
|---|---|
| Framework | Gradio, chosen because it binds directly to a Python inference function and needs no separate frontend build |
| Layout | Two panes, source and target, with an explicit direction switch and no automatic detection |
| Direction control | Two labelled buttons, never a detector, matching the CLI contract of Chapter 17 |
| Input limit | Enforced client-side at the same 512-token limit, with the refusal message shown before submission |
| Latency handling | A queue with a visible position and an estimated wait derived from the measured per-sentence cost |
| Model metadata | Always visible: base model, revision, adapter loaded or not. A user must be able to see what produced the text |
| Scripts | Noto Serif Ethiopic for Amharic, a Latin face for Afaan Oromoo, both specified in the font stack |
| Copy and export | Copy to clipboard; no server-side storage of anything a user types |
| Error states | Every refusal from {{tbl:refusals}} surfaced with its reason, never a generic failure |
| Accessibility | Labelled inputs, keyboard operation throughout, state never signalled by colour alone |

The row that matters most for this project is the metadata row. A translation interface that
does not say which model produced the text invites a reader to attribute the output to the
project's own training, which in this project's current state would be wrong: the only model
worth serving is the frozen pretrained one.

## Deployment constraints

@@tbl deployment | Deployment options against this project's measured constraints.
| Option | Fit | Reason |
|---|---|---|
| Local only, on the project machine | **Current position** | 2,346.5 MiB of weights and 5,043.2 MiB peak resident fit in 15.5 GiB; latency is tolerable for a demonstration |
| Free hosted CPU tier | Poor | 2.3 GiB of weights to download on every cold start, and a per-request timeout shorter than one translation |
| Rented GPU instance | Viable later | Removes the latency problem; costs money the project has not spent |
| Public deployment of the adapter | **Refused** | CC-BY-NC-4.0 base, and a 39-step pilot artifact is not fit for anyone to use |

## What remains to build

1. The Gradio application in `app/`, binding to `fidelqubee.inference`.
2. A queue, because concurrent requests on four cores would otherwise block each other.
3. The refusal surface, mapping each exception type to a message a non-programmer can act on.
4. Font loading and script rendering verification for both languages.
5. An accessibility pass: labels, keyboard, focus visibility, no colour-only state.
6. A decision on publication, which is a licensing question before it is a technical one.

Items 1 to 5 are a day of work. Item 6 is not, and it is the one that gates the others.

## The demonstration consequence

The course requires a live translation application to be demonstrated. **It will be
demonstrated in a terminal**, with `fq amharic` and `fq oromo`, against the frozen pretrained
model with the adapter available as a flag. Appendix E scripts that demonstration, including
the sentence to use and the expected latency, so that nobody is waiting at a prompt wondering
whether it has hung.
