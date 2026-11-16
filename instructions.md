# How to play DetectivIA

You are a detective. Someone has been murdered, and everyone who was in the house is still
there. Search the rooms for evidence, question the people in the house, and name the
killer.

The characters are played by an AI running on your own GPU. You talk to them in plain
English, and **how you talk matters**. Someone you treat kindly may trust you with what they
saw. Someone you push too hard may get scared, get suspicious, or refuse to speak to you.
Some of them will lie.

There are two ways to play: in the browser (section 1) or in the terminal (section 2
onwards). Both use the same cases and the same characters.

## 1. Play in the browser

You need two terminals, both opened in the project folder (`~/PycharmProjects/DetectivIA`).

**Terminal 1: start the AI** and leave it running:

```bash
./infra/ollama/serve.sh
```

**Terminal 2: start the game:**

```bash
./infra/web.sh
```

Then open **http://localhost:5173** in your browser.

**Language.** The switch at the top right (English / Español) changes the language of the
page, and of the next case you have written. A case stays in the language it was written
in, shown on its card: its people answer in that language, so speak to them in it.

**The menu.** Every case is listed with its place, how many suspects it has and whether
you have played it. Press **Play** on one. Or use **Write a new case**: you can say where
it should happen ("a 1950s ocean liner"), press **Write it**, and wait about four minutes
while the page shows what is being written. When it is ready, press **Play it**.

**The game screen** has three parts:

- **Left: people and places.** Press a person to talk to them. Press **Search** next to a
  place to look for evidence there. When someone
  tells you where to look, the place is marked **new lead**: search it again.
- **Middle: the conversation.** Type what you want to say and press Enter. The three bars
  show that person's trust, fear and suspicion toward you.
- **Right: your evidence.** Press a piece of evidence to read it. Press **Show** on it and
  it will be shown to the person with your next line.

At the top, **Case file** shows the briefing again, and **Accuse** lets you name the
killer, the motive, the method and the evidence. That ends the case and shows your score
and what really happened.

If a reply makes no sense, press **Makes no sense?** under it. It is saved with the
conversation so the game can be improved.

You can close the page and come back: the game is still there as long as Terminal 2 keeps
running. Every game is also saved in `data/play/`.

How interrogation works, scoring and tips are the same as in the terminal: see sections 5
to 7.

## 2. Play in the terminal

You need two terminals, both opened in the project folder (`~/PycharmProjects/DetectivIA`).

**Terminal 1: start the AI** and leave it running:

```bash
./infra/ollama/serve.sh
```

**Terminal 2: start the game:**

```bash
uv run detectivia-play
```

The first reply takes a few extra seconds while the model loads. After that, each answer
takes about 3–9 seconds.

## 3. Choose a case

`uv run detectivia-play` always opens the same case, the one written by hand (Ashcombe
Manor). To play any other case, use the command below instead. It needs the AI running in
Terminal 1 as well.

**See the list and pick one:**

```bash
uv run detectivia-casegen play --pick
```

It lists the cases there are to play, newest first, and asks for a number:

```
   1. Silent Code                  3 suspects, 4 people  13 Nov 12:20, generated
   2. Shadows on the Set           3 suspects, 4 people  13 Nov 12:14, generated
   3. The Torn Letter at Ashcombe Manor 3 suspects, 4 people  11 Nov 18:23, written by hand
Which one? (number, or Enter to leave)
```

Each line shows the title, how many suspects and people it has, when it was made and where
it comes from: `generated` or `written by hand`. Cases made during a benchmark run are not
listed. A case you have already finished is marked `(played)`. Fewer suspects means
an easier case.

**Or name it:** type part of the title, in any case.

```bash
uv run detectivia-casegen play shadows
uv run detectivia-casegen play "last orders"
```

If one case matches, it starts. If several do, you get the short list to pick from.

**Or let the game choose:** with no name it opens the newest generated case you have not
played, and writes a new one if there is none (about 4 minutes).

```bash
uv run detectivia-casegen play
```

Add `--debug` to any of these to see how the game reads you (section 8).

Finishing a `generated` case with an accusation tells the game how hard it was for you, and
the next case it writes is adjusted. The other kinds of case do not change that.

## 4. Commands

Anything you type that doesn't start with `/` is said out loud to the person you're
talking to.

| Command | What it does |
|---|---|
| `/cast` | List the people in the house |
| `/talk <name>` | Start talking to someone. A first name or id works: `/talk rosa` |
| `/locations` | List the places you can search |
| `/search <place>` | Search a place for evidence: `/search study`. Search again after a `New lead` |
| `/inv` | List the evidence you hold |
| `/show <clue> [words]` | Show a piece of evidence to the person you're talking to, optionally with a remark: `/show torn_letter Explain this.` |
| `/state` | See the current person's trust, fear and suspicion |
| `/accuse` | Name the killer. **This ends the game.** |
| `/debug` | Show how the game interpreted your last line (section 8) |
| `/help` | Show the commands |
| `/quit` | Leave the game |

Evidence is referred to by its id, shown in brackets when you find it, e.g.
`[torn_letter]`. Use `/inv` to see them again.

## 5. How interrogation works

Every character has a level of **trust**, **fear** and **suspicion** toward you. Each line
you say is read as one or more approaches:

| Approach | Example | Usual effect |
|---|---|---|
| Empathy | "This must be very hard for you." | Trust goes up |
| Flattery | "Someone as sharp as you must have noticed something." | Trust up, but overdo it and they grow suspicious |
| Pressure | "Answer the question." | Fear goes up, trust down |
| Accusation | "You're lying to me." | Fear and suspicion go up |
| Threat | "Talk, or you'll spend the night in a cell." | Big jump in fear; trust drops sharply |
| Evidence | `/show gate_log` | Fear goes up; can unlock what they're hiding |
| Bluff | "We already know about the money." | Can work, but if they see through it, trust falls |
| Contradiction | "You said you were in bed, yet this receipt..." | Strong, but only once they've actually lied to you |

Things to know:

- **People differ.** A timid maid opens up to kindness and freezes under threats. A proud
  aristocrat responds to flattery. A guilty man may only crack when faced with hard
  evidence.
- **Repetition wears off.** Each time you use the same approach on the same person, it
  works a little less.
- **Push too hard and they shut down.** A very suspicious person may refuse to talk for a
  couple of turns. Give them a moment, or be kind, and they'll come back.
- **Secrets have triggers.** Someone may only tell you what they saw once they trust you
  enough, once you show them the right piece of evidence, or once they're frightened
  enough. Asking about the right subject matters too.
- **Open questions help.** "Is there anything else you're not telling me?" can bring out
  something they're ready to share.
- **Testimony is evidence.** When someone tells you something important, it's added to
  your evidence (`New evidence [...]`) and you can show it to others.

## 6. Making an accusation

When you're ready, type `/accuse`. You'll be asked:

1. **Who** is the killer
2. **Why** they did it (the motive)
3. **How** they did it (the method)
4. **Which evidence** proves it: the evidence ids, separated by spaces

You can back out at the final confirmation. Once you confirm, the case is closed.

**Scoring (out of 100):**

| | Points |
|---|---|
| Correct killer | 50. Name the wrong person and you score 0. |
| Correct motive | 20 (10 if partly right) |
| Correct method | 20 (10 if partly right) |
| Key evidence cited | up to 10 |

90 or more makes you a *Master detective*, 70 or more an *Inspector*. After the verdict, the
game tells you what really happened.

## 7. Tips

- Search every room early. Evidence is your strongest tool.
- A first search does not find everything. Some things are out of sight until someone
  tells you where to look; the game then says `New lead` and that place is worth searching
  again.
- Talk to the witnesses before the suspects. Witnesses often know something that unlocks a
  suspect.
- Watch `/state`. If fear is high and trust is low, you may get more by changing tack.
- Remember what people tell you. A lie you catch is worth confronting them with later.
- Don't accuse on a hunch. Motive, method and evidence all add to your score.

## 8. Seeing how the game reads you

Start with `uv run detectivia-play --debug`, or type `/debug` during play, to see what
happens behind each answer:

```
[tactics  empathy:0.9]                 how your line was read
[topics   argument, evening]           what you were asking about
[delta    trust +0.16 ...]             how their feelings changed
[action   reveal reveal=[...]]         what they decided to do (reveal, lie, deflect...)
[check    ok]                          the reply was checked for slips
```

This shows hidden information, so it spoils some of the mystery.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `Can't reach the LLM` | The AI isn't running. Start `./infra/ollama/serve.sh` in another terminal. |
| `model "mistral-nemo" not found` | Download it once: `ollama pull mistral-nemo` (the characters). Writing new cases also needs `ollama pull qwen3:14b`. |
| Replies are very slow | Check `ollama ps` shows `100% GPU`. Close other programs using the GPU. |
| Warning about `VIRTUAL_ENV` | Harmless. Run `deactivate` first to hide it. |
| `ollama: command not found` | Add `~/.local/bin` to your `PATH`, or run `~/.local/ollama/bin/ollama` directly. |

To play another case, see section 3. A file path also works with either command:
`uv run detectivia-play path/to/case.json`.
