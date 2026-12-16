# Publishing the demo on Hugging Face Spaces (free)

1. Sign up at huggingface.co.
2. New → Space. Name: `unwan`. SDK: **Docker**, template **Blank**. Hardware: **CPU basic (free)**.
   Visibility: Public. Create.
3. In the new Space: Files → Add file → Upload files. Upload `Dockerfile` and `README.md` from
   this folder (replace the README the Space created). Commit.
4. The Space builds (about 5 minutes; the log is under "Logs"). When it says Running, try an
   example and answer the question.
5. Put the Space URL at the top of the GitHub README.

To update the demo after new commits on GitHub: Settings → Factory rebuild.

The free tier sleeps after 48 hours without visitors; the first visit after that takes about a
minute to wake it. Memory use is about 0.5 GB of the 16 GB allowed.
