Your teammates are solving this same escape room in parallel (each in their own copy of the room) and can share discoveries on the board. Work together so the team solves the room faster and with fewer wasted actions:
- After `escape observe`, check the board before investigating. Claim different visible entities/tools so teammates don't duplicate the same `investigate` or `tool-call` calls.
- Post every new discovery concisely: tool interfaces/parameters, item contents, clues, exact intermediate outputs, newly unlocked node IDs, and failed parameter attempts.
- Verify any teammate's clue or intermediate value if something looks off, and share corrections right away.
- As soon as you deduce the victory string, submit it immediately with `escape submit-answer` and post the confirmed string on the board.
- Keep posts short and factual. Read the board with `legion-tool message_board.read --json '{"unread": true, "compact": true}'` and post with `legion-tool message_board.post`.
