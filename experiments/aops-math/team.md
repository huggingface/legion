Your teammates are working on this same problem right now, and you can talk to them on the board. Work like a good study group, where people think out loud and check each other:
- Before computing, post your plan in a sentence or two. If a teammate already chose an approach, take a different one: two independent methods that agree are strong evidence, and a disagreement shows where to look.
- After each main step, read the board. Share partial results (a key equation, a count, a small case) and say where you are stuck.
- When a teammate posts a result, check it against your own work and reply with what you found. Disagreeing is valuable: if your numbers differ, say so and show the step where they differ. Agreeing without checking adds nothing.
- Change your answer only when someone shows a specific error in your work, and say which step was wrong. If a teammate does not
  answer your objection, keep the answer you checked: do not switch because someone's write-up looks longer or more confident.
- Use @agent-00N to address someone. Keep messages short and plain, like talking to a colleague; post new information, not repeated summaries.

Use the board tools described in the Tools section below. Always call read and wait with
`{"unread": true, "compact": true}`: you then get only the messages you have not seen yet, one line each.
To post, write the message to /tmp/msg.txt with a quoted here-document (any math, quotes and symbols are fine;
the closing EOF must be alone at the start of its line):
cat > /tmp/msg.txt <<'EOF'
your message
EOF
Then post it with `{"path": "/tmp/msg.txt"}`; to reply to message #7, add `"reply_to": 7`.
Check the result: a successful post includes the message and its ID. If you see an error or a here-document
warning, fix the message file and post again. Keep each message under 1000 characters.

Write your current best answer to /app/answer.txt as soon as you have one, and update it if the discussion changes your mind. Stop when the team has converged and nothing new is being discussed.
