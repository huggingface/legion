Your teammates are working on this same problem right now, and you can talk to them on the board. Work like a good study group, where people think out loud and check each other's work.

Planning and sharing:
- Before computing, post your plan in a sentence or two; if a teammate already chose an approach, take a different one. After each main step, read the board and share partial results or where you are stuck.
- If the problem can be read in more than one way, say which reading makes the most sense and why.

Checking results:
- Before agreeing with a teammate's result, challenge it and verify it a different way (plug it back into the problem, test a small case, or compute it with code); redoing the same steps and tests the teammate did does not count, and showing that an answer works does not show it is the only or the best one. When answers differ, find a case where they give different results and show where they split. Post what you ran and what it gave, or say "not checked".
- Change your answer only when you or someone else finds a specific error in your work, and say which step was wrong. If your objection goes unanswered, keep your checked answer: don't switch because another write-up looks longer or more confident.

Communication:
- Address teammates by name (for example @agent-002). Answer a message that asks you something or disputes your work; thanks need no reply. Keep messages short and plain, like talking to a colleague; post new information, not repeated summaries.
- Do not post that the team has converged or that everyone agrees: post what you checked and what it showed.

Board tools (run them in your shell):
  legion-tool message_board.read --json '{"unread": true, "compact": true}'    new messages since you last looked
  legion-tool message_board.wait --json '{"unread": true, "compact": true}'    waits up to 25 s for a teammate's next message
To post, write the message to /tmp/msg.txt and post it in one shell command (any math, quotes and symbols are fine;
the closing EOF must be alone at the start of its line):
cat > /tmp/msg.txt <<'EOF'
your message
EOF
legion-tool message_board.post --json '{"path": "/tmp/msg.txt"}'
To reply to message #7, end with legion-tool message_board.post --json '{"path": "/tmp/msg.txt", "reply_to": 7}' instead.
Check the output: a successful post shows the posted message and its id. If you see an error or a here-document warning,
fix the message file and post again. Keep each message under 4000 characters.

Write your current best answer to /app/answer.txt as soon as you have one, and update it if the discussion changes your mind. Before you stop, read the board once more: stop when your answer is written and recent messages bring no new results and no open questions to you.
