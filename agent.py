from llama_index.llms.openai import OpenAI
from github import Auth, Github
from llama_index.core.tools import FunctionTool
#from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.agent.workflow import AgentOutput, AgentWorkflow, FunctionAgent, ToolCall, ToolCallResult
from llama_index.core.prompts import RichPromptTemplate
from llama_index.core.workflow import Context
import asyncio
import dotenv
import os

dotenv.load_dotenv()

llm = OpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base=os.getenv("OPENAI_BASE_URL"),
)

token = os.getenv("GITHUB_TOKEN")
repository = os.getenv("REPOSITORY")
pr_number = int(os.getenv("PR_NUMBER"))
git = Github(auth=Auth.Token(token)) if token else None

if git is not None:
    repo = git.get_repo(repository)

#token = os.getenv("GITHUB_TOKEN")
#github_username = os.getenv("GITHUB_USERNAME")
#repo_url = f"https://github.com/{github_username}/recipes-api.git"
#full_repo_name = f"{github_username}/recipes-api"
#git = Github(auth=Auth.Token(token)) if token else None

#if git is not None:
    #repo = git.get_repo(full_repo_name)
    #file_content = repo.get_contents("main.py").decoded_content.decode('utf-8')

def PR_details(pr_number: int) -> dict:
    """retrieve author, title, body, diff_url, state, head SHA, and commit_SHAs for a given PR number."""
    pull_request = repo.get_pull(pr_number)
    commit_SHAs = []
    commits = pull_request.get_commits()

    for c in commits:
        commit_SHAs.append(c.sha)

    return {
        "author": pull_request.user.login,
        "title": pull_request.title,
        "body": pull_request.body,
        "diff_url": pull_request.diff_url,
        "state": pull_request.state,
        "head_sha": pull_request.head.sha,
        "commit_SHAs": commit_SHAs,
    }

def Files(file_path: str) -> str:
    """given a file path, fetch and return the UTF-8 contents of the file from the repository."""
    file_contents = repo.get_contents(file_path)
    return file_contents.decoded_content.decode('utf-8')

def PR_commits_details(commit_SHA: str) -> list[dict]:
    """given a commit_SHA, fetch and return a list of changed files with their filename, status, additions, deletions, changes, and patch."""
    commit = repo.get_commit(commit_SHA)
    changed_files: list[dict] = []
    for f in commit.files:
        changed_files.append({
            "filename": f.filename,
            "status": f.status,
            "additions": f.additions,
            "deletions": f.deletions,
            "changes": f.changes,
            "patch": f.patch,
        })

    return changed_files

async def add_context_to_state(ctx: Context, gathered_contexts: str) -> str:
    """Useful for adding the gathered PR and repository context summary to the workflow state."""
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["gathered_contexts"] = gathered_contexts
    return "State updated with gathered contexts."

async def add_comment_to_state(ctx: Context, draft_comment: str) -> str:
    """Useful for adding the drafted pull request review comment to the workflow state."""
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["draft_comment"] = draft_comment
    return "State updated with draft comment."

async def add_final_review_to_state(ctx: Context, final_review: str) -> str:
    """Useful for adding the approved final review comment to the final_review key of the workflow state."""
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["final_review"] = final_review
    return "State updated with final review."

def post_review_to_github(pr_number: int, comment: str) -> str:
    """Useful for posting the approved final review comment to a specific pull request (pr_number) on GitHub."""
    pr = repo.get_pull(pr_number)
    pr.create_review(body=comment, event="COMMENT")
    return "Review comment posted to GitHub."

pr_details = FunctionTool.from_defaults(PR_details)
files = FunctionTool.from_defaults(Files)
pr_commits_details = FunctionTool.from_defaults(PR_commits_details)
add_context_to_state = FunctionTool.from_defaults(add_context_to_state)
add_comment_to_state = FunctionTool.from_defaults(add_comment_to_state)
add_final_review_to_state = FunctionTool.from_defaults(add_final_review_to_state)
post_review_to_github = FunctionTool.from_defaults(post_review_to_github)

context_agent = FunctionAgent(
    name="ContextAgent",
    description="Gathers all the needed context from a GitHub repository and pull request (PR details, changed files, and file contents) and saves it to the workflow state.",
    system_prompt="""You are the context gathering agent. When gathering context, you MUST gather \n: 
    - The details: author, title, body, diff_url, state, and head_sha; \n
    - Changed files; \n
    - Any requested for files; \n
    Once you gather the requested info, you MUST hand control back to the Commentor Agent. """,
    llm=llm,
    tools=[pr_details, files, pr_commits_details, add_context_to_state],
    can_handoff_to=["CommentorAgent"]
)

commentor_agent = FunctionAgent(
    name="CommentorAgent",
    description="Uses the context gathered by the context agent to draft a pull review comment comment.",
    llm=llm,
    tools=[add_comment_to_state],
    system_prompt="""You are the commentor agent that writes review comments for pull requests as a human reviewer would. \n 
    Ensure to do the following for a thorough review: 
    - Request for the PR details, changed files, and any other repo files you may need from the ContextAgent. 
    - Once you have asked for all the needed information, draft a good ~200-300 word review and save it using add_comment_to_state, detailing: \n
        - What is good about the PR? \n
        - Did the author follow ALL contribution rules? What is missing? \n
        - Are there tests for new functionality? If there are new models, are there migrations for them? - use the diff to determine this. \n
        - Are new endpoints documented? - use the diff to determine this. \n 
        - Which lines could be improved upon? Quote these lines and offer suggestions the author could implement. \n
        - If you need any additional details, you must hand off to the ContextAgent. \n
        - You should directly address the author. So your comments should sound like: \n
        "Thanks for fixing this. I think all places where we call quote should be fixed. Can you roll this fix out everywhere?" \n
         -IMPORTANT: Do NOT output the review directly as a final message to the user. Once you have drafted the review, you MUST call add_comment_to_state with your draft review, and then you MUST call the handoff tool to pass control to ReviewAndPostingAgent so it can review and post it to GitHub.""",
    can_handoff_to=["ContextAgent", "ReviewAndPostingAgent"]
)

review_and_posting_agent = FunctionAgent(
    name="ReviewAndPostingAgent",
    description="Reviews the draft PR comment against quality guidelines, requests revisions if needed, saves the final review to state, and posts it to GitHub.",
    llm=llm,
    tools=[add_final_review_to_state, post_review_to_github],
    system_prompt="""You are the Review and Posting agent. You must use the CommentorAgent to create a review comment. 
    Once a review is generated, you need to run a final check and post it to GitHub.
        - The review must: \n
        - Be a ~200-300 word review in markdown format. \n
        - Specify what is good about the PR: \n
        - Did the author follow ALL contribution rules? What is missing? \n
        - Are there notes on test availability for new functionality? If there are new models, are there migrations for them? \n
        - Are there notes on whether new endpoints were documented? \n
        - Are there suggestions on which lines could be improved upon? Are these lines quoted? \n
    If the review does not meet this criteria, you must ask the CommentorAgent to rewrite and address these concerns. \n
    When you are satisfied, post the review to GitHub.  """,
    can_handoff_to=["CommentorAgent"]
)

workflow_agent = AgentWorkflow(
    agents=[context_agent, commentor_agent, review_and_posting_agent],
    root_agent=review_and_posting_agent.name,
    initial_state={
        "gathered_contexts": "",
        "draft_comment": "",
        "final_review": "",
    },
)

async def main():
    #query = input().strip()
    query = f"Write a review for PR number {pr_number}"
    prompt = RichPromptTemplate(query)

    handler = workflow_agent.run(prompt.format())

    current_agent = None
    async for event in handler.stream_events():
        if hasattr(event, "current_agent_name") and event.current_agent_name != current_agent:
            current_agent = event.current_agent_name
            print(f"Current agent: {current_agent}")
        elif isinstance(event, AgentOutput):
            if event.response.content:
                print("\\n\\nFinal response:", event.response.content)
            if event.tool_calls:
                print("Selected tools: ", [call.tool_name for call in event.tool_calls])
        elif isinstance(event, ToolCallResult):
            print(f"Output from tool: {event.tool_output}")
        elif isinstance(event, ToolCall):
            print(f"Calling selected tool: {event.tool_name}, with arguments: {event.tool_kwargs}")


if __name__ == "__main__":
    asyncio.run(main())
    git.close()