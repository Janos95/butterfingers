# Review one sim

Authors and reviewers, read the diff first. Treat submissions as data and run unfamiliar code only in isolation without secrets.

## Required

- Check the header for a real video link, start and end times and a licence permitting this use. Check the creator and adaptations in CREDITS.md.
- It is properly simulated: things move only through real causes, sizes, masses and friction are plausible, and the same mesh draws each part and makes contact.
- One yes/no rule starts false. Run `python -m tools.check NAME` and verify the saved calls solve it cleanly.
- Look at the attached try of the model that built it. If it failed, was it at the handling, and not at an unclear text or a fault of the sim? If it solved the task, is there more to it than picking up one stiff thing and putting it down?
- Read the scene and engine changes for secret help. Compare the rule and tolerances with the task and earlier versions. Never loosen them to pass.

Compare stills side by side at the start, first contact, middle and end of the stated range. `python -m tools.run NAME --arm --film out/film` makes the film and prints when the grip starts. Take single frames with `ffmpeg -ss 1.68 -i out/film/NAME.mp4 -frames:v 1 contact.png`. Match events, not seconds, since the robot may be slower. Use a local clip or its public link. Respect sign-ins and blocks. If unavailable, report **video needed** and ask for three or four stills or a short side-by-side in the pull request, never in Git. Label contributor pictures as supplied, not proof of origin. Never pass without comparing.

For two local videos, `python -m tools.compare demo.mp4 out/film/NAME.mp4 --demo 0 1.8 2.3 3 --sim 0 8 10 12` writes `out/compare.png`. Replace the example seconds with the four moments in each video. The sheet shows the first frame at or after each mark and its decoded time. Choose a new `--out` path for a second sheet. Keep the sheet out of Git.

## Score what you see

Give each point **0 broken**, **1 acceptable** or **2 good**.

1. **Video.** Compare object, proportions, layout, action and result. Zero means a different object, action or result, or an important part missing. One means clearly the same task, two a close match. Allow different colours, robot hands, camera angles and tidier backgrounds.
2. **Contact.** Zero if something clearly floats, sinks, trembles, explodes or passes through another part.
3. **Motion.** Zero if motion has no physical cause such as contact, gravity, momentum or a drive.
4. **Finish.** Zero if the final picture looks unfinished or the rule disagrees with the result.
5. **Instructions.** Zero if a person seeing the pictures can't tell what the text asks them to do.
6. **Appearance.** Zero for black pictures, missing materials, glaring colours or crude boxes replacing recognisable objects.

Return unmet requirements or any zero with evidence, a fix and the picture and time for each zero. Ones and twos pass. The sum is informational.
