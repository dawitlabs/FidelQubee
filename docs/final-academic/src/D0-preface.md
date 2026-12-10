# Before you present

This guide prepares a live demonstration and a defense. It has three parts: the demonstration
script with its commands and timings, a slide-by-slide outline, and prepared answers to the
questions that are most likely to be hostile.

## The position to hold

The project has a complete, measured method and very little data it is allowed to train on.
Its one adaptation experiment produced no detectable improvement, and it reports that. Three
of the six demonstration requirements can only be shown partially.

**State all of that in the first two minutes.** An examiner who hears it from you reads the
rest as rigour. An examiner who discovers it in question time reads it as concealment, and
then doubts the parts that are solid.

## What is genuinely strong here

- A real bug found in a widely used training library, with the measurement that proves it,
  the fix in both entry points, and a gate verified by mutation.
- Random-output floors measured per direction, which almost no student project does, and
  which is what makes a 29.89 interpretable.
- A statistical decision rule registered before measurement, which then prevented a false
  claim when development and test disagreed.
- Two test gates found to be catching nothing, reported rather than quietly fixed.
- A governance model where the trainer refuses unauthorized data instead of filtering it.

## What not to do

- Do not call the 39-step pilot "our trained model".
- Do not present the development-set improvement as a result.
- Do not describe the million-scale programme as completed work.
- Do not call any automated inspection "human evaluation".
- Do not quote a number without its label: measured, estimated or planned.
