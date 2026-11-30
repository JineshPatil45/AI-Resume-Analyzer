"""Local evaluation script to test the full resume analysis pipeline on sample resumes."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.ai_analyzer import get_ai_analyzer
from app.services.nlp_processor import compare_resume_and_jd
from app.services.resume_parser import parse_resume
from app.services.scoring_engine import calculate_candidate_score


def main() -> int:
    """Run parsing, NLP matching, AI analysis, and scoring across sample resumes."""
    parser = argparse.ArgumentParser(description="Evaluate AI Resume Analyzer on sample resumes.")
    parser.add_argument(
        "--resumes-dir",
        type=Path,
        default=PROJECT_ROOT / "sample_resumes",
        help="Directory containing sample PDF/DOCX resumes.",
    )
    parser.add_argument(
        "--jd-file",
        type=Path,
        default=PROJECT_ROOT / "sample_resumes" / "sample_job_description.txt",
        help="Path to the target job description text file.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live Google Gemini API (requires GEMINI_API_KEY in .env). Defaults to offline mock mode.",
    )
    args = parser.parse_args()

    if not args.jd_file.is_file():
        print(f"Job description file not found: {args.jd_file}")
        return 1

    job_description = args.jd_file.read_text(encoding="utf-8").strip()
    resume_files = sorted(
        p for p in args.resumes_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".docx"}
    )
    if not resume_files:
        print(f"No PDF/DOCX resumes found in {args.resumes_dir}")
        return 1

    settings = get_settings()
    analyzer = get_ai_analyzer(settings, force_mock=not args.live)
    mode_label = "Gemini (Live)" if args.live else "MockAIAnalyzer (Offline)"

    print(f"Running evaluation in {mode_label} mode against: {args.jd_file.name}")
    print("-" * 86)
    print(f"{'Resume':<32} {'Score':>7} {'Tier':<15} {'NLP%':>6} {'Matched / Missing'}")
    print("-" * 86)

    for resume_path in resume_files:
        parsed = parse_resume(resume_path)
        nlp = compare_resume_and_jd(parsed.raw_text, job_description)
        ai_result = analyzer.analyze(
            parsed.raw_text,
            job_description,
            nlp_comparison=nlp,
            resume_sections=parsed.sections,
        )
        scoring = calculate_candidate_score(ai_result, nlp_comparison=nlp)
        matched = ", ".join(nlp.matched_skills[:4]) or "None"
        missing = ", ".join(nlp.missing_skills[:3]) or "None"
        print(
            f"{resume_path.name:<32} {scoring.overall_score:>6.1f}  {scoring.match_tier:<15} "
            f"{nlp.skill_match_percentage:>5.1f}%  +{matched} | -{missing}"
        )

    print("-" * 86)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
