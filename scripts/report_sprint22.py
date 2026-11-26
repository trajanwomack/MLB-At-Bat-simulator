"""Build Sprint 2.2 aggregate exports/figures from the private completed run."""
import argparse
import json
from pathlib import Path
from mlb_at_bat.validation_reporting import export_validation,render_figures,render_markdown


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private',type=Path,default=Path('data/models/sprint22_validation_v2'))
    parser.add_argument('--output',type=Path,default=Path('reports/sprint-22'))
    args=parser.parse_args()
    narrative=args.output.parent/(args.output.name+'.md')
    if narrative.exists():raise ValueError('Existing narrative report preserved')
    summary=export_validation(args.private,args.output)
    render_figures(summary,args.output)
    verification_path=args.output.parent/(args.output.name+'-verification.json')
    verification=json.loads(verification_path.read_text()) if verification_path.exists() else None
    render_markdown(summary,narrative,verification=verification)

if __name__=='__main__':main()
