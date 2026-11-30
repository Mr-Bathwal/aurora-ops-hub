# =====================================================================================
# FILE: main.py  -  THE ORIGINAL COMMAND-LINE MENU (the first version, before the web console)
# =====================================================================================
# WHAT IT IS: a simple terminal menu that calls the same Python functions the API later wrapped.
# KEYWORDS: CLI, entry point, specialist agents, orchestrator ('Smart Mode'), auto_ops ('Auto
# Diagnose & Fix').
# HOW IT CONNECTS: api.py exposes the same five capabilities over HTTP for the Next.js console.
# Hide cosmetic deprecation warnings so the menu stays clean.
# CROSS-Q (brief): WHY a terminal menu?  A: this is the original CLI version of the platform, kept
# so every agent can be run without the web server or the console UI; api.py exposes the same
# functions over HTTP. HONEST NOTES: the invalid-choice message says 1-4 although the menu has 5
# options; there is no quit option (stop with Ctrl+C); input is not validated beyond the five
# choices; the LLM provider key (Groq) must be set in the environment (see agents.py) or the agent
# calls fail.
import warnings
warnings.filterwarnings("ignore")   # hides the cosmetic deprecation warnings for a clean menu

# The three specialist agent runners (each returns a text report).
from agents import run_system_health, run_log_analyzer, run_backup_dr

# The LLM router that picks one specialist from plain English.
from orchestrator import run_orchestrator

# The diagnose -> decide -> act -> verify LangGraph chain.
from auto_ops import run_auto_ops

# Print the numbered menu (options 1-3 are single agents, 4 is the router, 5 is the full chain).
def show_menu():
    print("\n" + "=" * 48)
    print("            IT OPS ASSISTANT HUB")
    print("=" * 48)
    print("Choose an agent:")
    print("  1. System Health Agent   - check CPU, memory, disk")
    print("  2. Log Analyzer Agent    - summarize a log file")
    print("  3. Backup & DR Agent     - back up data, check DR status")
    print("  4. Smart Mode            - just describe what you need")
    print("  5. Auto Diagnose & Fix - find and remediate problems automatically")

# Main loop: show the menu, read a choice, run it, repeat until the process is stopped.
# Endless loop by design: the menu re-appears after each run.
def main():
    while True:
        show_menu()
        # input() blocks for a typed choice; strip() removes stray spaces.
        choice = input("\nEnter your choice (1-5): ").strip()

        # Option 1 -> System Health agent (CPU, memory, disk, processes...).
        if choice == "1":
            print("\n[ System Health Agent running... ]\n")
            print(run_system_health())
        # Option 2 -> Log Analyzer agent.
        elif choice == "2":
            print("\n[ Log Analyzer Agent running... ]\n")
            print(run_log_analyzer())
        # Option 3 -> Backup & DR agent.
        elif choice == "3":
            print("\n[ Backup & DR Agent running... ]\n")
            print(run_backup_dr())
        # Option 4 -> 'Smart Mode': the user describes the problem and the LLM router chooses the
        # agent.
        elif choice == "4":
            request = input("\nWhat do you need? ").strip()
            print("\n[ Orchestrator routing your request... ]\n")
            print(run_orchestrator(request))
        # Option 5 -> the full diagnose -> decide -> act -> verify chain.
        elif choice == "5":
            print("\n[ Auto Diagnose & Fix running... ]\n")
            print(run_auto_ops())
        # Any other input just reprints the menu after a hint.
        else:
            # (wording nit) the text says 1-4 but option 5 exists.
            print("Invalid choice — please enter 1, 2, 3, or 4.")

# Run only when started as a script (python main.py), not when imported by another module.
if __name__ == "__main__":
    main()