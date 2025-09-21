#!/usr/bin/env python3
"""
Command-line interface for AI Content Authenticity Detector.
"""

import asyncio
import argparse
import sys
import os
from pathlib import Path
import json
import time

# Add src to path
sys.path.append('src')

from src.authenticity_detector import AuthenticityDetector, DetectionResult
from src.utils.config import Config
from src.utils.logger import setup_logger


def create_parser():
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(
        description='AI Content Authenticity Detector - Detect AI-generated content',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --text "This is sample text to analyze"
  %(prog)s --image "path/to/image.jpg"
  %(prog)s --audio "path/to/audio.wav"
  %(prog)s --batch "path/to/directory/"
  %(prog)s --file "document.txt" --detailed
        """
    )
    
    # Content input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--text', '-t',
        help='Text content to analyze'
    )
    input_group.add_argument(
        '--image', '-i',
        help='Path to image file to analyze'
    )
    input_group.add_argument(
        '--audio', '-a',
        help='Path to audio file to analyze'
    )
    input_group.add_argument(
        '--file', '-f',
        help='Path to file to analyze (auto-detect type)'
    )
    input_group.add_argument(
        '--batch', '-b',
        help='Path to directory for batch analysis'
    )
    
    # Analysis options
    parser.add_argument(
        '--detailed', '-d',
        action='store_true',
        help='Include detailed analysis breakdown'
    )
    parser.add_argument(
        '--no-ensemble',
        action='store_true',
        help='Disable ensemble detection (faster but less accurate)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.7,
        help='Authenticity threshold (0.0-1.0, default: 0.7)'
    )
    
    # Output options
    parser.add_argument(
        '--output', '-o',
        help='Output file path (JSON format)'
    )
    parser.add_argument(
        '--format',
        choices=['json', 'csv', 'text'],
        default='text',
        help='Output format (default: text)'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress progress messages'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    # Configuration
    parser.add_argument(
        '--config',
        help='Path to configuration file'
    )
    
    return parser


def determine_content_type(file_path):
    """Determine content type from file extension."""
    ext = Path(file_path).suffix.lower()
    
    if ext in ['.txt', '.md', '.doc', '.docx']:
        return 'text'
    elif ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']:
        return 'image'
    elif ext in ['.wav', '.mp3', '.flac', '.m4a', '.ogg']:
        return 'audio'
    elif ext in ['.mp4', '.avi', '.mov', '.mkv']:
        return 'video'
    else:
        return 'unknown'


def format_result_text(result: DetectionResult, threshold: float):
    """Format result for text output."""
    lines = []
    
    # Header
    lines.append("=" * 60)
    lines.append("AI CONTENT AUTHENTICITY ANALYSIS")
    lines.append("=" * 60)
    
    # Main result
    score = result.authenticity_score
    status = "✅ AUTHENTIC" if score >= threshold else "❌ AI-GENERATED" if score < 0.4 else "⚠️ SUSPICIOUS"
    
    lines.append(f"\nStatus: {status}")
    lines.append(f"Authenticity Score: {score:.1%}")
    lines.append(f"Confidence Level: {result.confidence:.1%}")
    lines.append(f"Risk Assessment: {result.risk_level}")
    lines.append(f"Analysis Time: {result.analysis_time:.2f}s")
    lines.append(f"Content Type: {result.content_type.title()}")
    
    # Model breakdown
    if result.model_results:
        lines.append("\n" + "-" * 40)
        lines.append("MODEL BREAKDOWN")
        lines.append("-" * 40)
        
        for model_name, model_result in result.model_results.items():
            if isinstance(model_result, dict) and "score" in model_result:
                model_score = model_result["score"]
                model_conf = model_result.get("confidence", 0)
                lines.append(f"{model_name.title():15}: {model_score:.3f} (conf: {model_conf:.3f})")
    
    # Detailed analysis
    if hasattr(result, 'detailed_analysis') and result.detailed_analysis:
        lines.append("\n" + "-" * 40)
        lines.append("DETAILED ANALYSIS")
        lines.append("-" * 40)
        
        detailed = result.detailed_analysis
        
        # Statistics
        if 'text_statistics' in detailed:
            stats = detailed['text_statistics']
            lines.append(f"Characters: {stats.get('character_count', 0):,}")
            lines.append(f"Words: {stats.get('word_count', 0):,}")
            lines.append(f"Sentences: {stats.get('sentence_count', 0):,}")
            lines.append(f"Avg Word Length: {stats.get('avg_word_length', 0):.1f}")
        
        # Indicators
        if 'detection_indicators' in detailed and detailed['detection_indicators']:
            lines.append("\nDetection Indicators:")
            for indicator in detailed['detection_indicators'][:5]:  # Limit to 5
                lines.append(f"  • {indicator}")
        
        # Recommendation
        if 'recommendation' in detailed:
            lines.append(f"\nRecommendation: {detailed['recommendation']}")
    
    lines.append("\n" + "=" * 60)
    
    return "\n".join(lines)


def format_result_json(result: DetectionResult):
    """Format result for JSON output."""
    return {
        "authenticity_score": result.authenticity_score,
        "confidence": result.confidence,
        "risk_level": result.risk_level,
        "is_authentic": result.is_authentic,
        "analysis_time": result.analysis_time,
        "content_type": result.content_type,
        "model_results": result.model_results,
        "detailed_analysis": result.detailed_analysis,
        "metadata": result.metadata
    }


def format_batch_results(results, format_type, threshold):
    """Format batch analysis results."""
    if format_type == 'json':
        return json.dumps([format_result_json(r) for r in results], indent=2)
    
    elif format_type == 'csv':
        import csv
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Header
        writer.writerow([
            'Content Type', 'Authenticity Score', 'Confidence', 
            'Risk Level', 'Is Authentic', 'Analysis Time'
        ])
        
        # Data
        for result in results:
            writer.writerow([
                result.content_type,
                f"{result.authenticity_score:.3f}",
                f"{result.confidence:.3f}",
                result.risk_level,
                result.is_authentic,
                f"{result.analysis_time:.3f}"
            ])
        
        return output.getvalue()
    
    else:  # text format
        lines = []
        lines.append("=" * 80)
        lines.append("BATCH ANALYSIS RESULTS")
        lines.append("=" * 80)
        
        # Summary
        total = len(results)
        authentic = sum(1 for r in results if r.authenticity_score >= threshold)
        suspicious = sum(1 for r in results if 0.4 <= r.authenticity_score < threshold)
        fake = sum(1 for r in results if r.authenticity_score < 0.4)
        avg_score = sum(r.authenticity_score for r in results) / total if total > 0 else 0
        
        lines.append(f"\nSummary:")
        lines.append(f"  Total Items: {total}")
        lines.append(f"  Authentic: {authentic} ({authentic/total*100:.1f}%)")
        lines.append(f"  Suspicious: {suspicious} ({suspicious/total*100:.1f}%)")
        lines.append(f"  AI-Generated: {fake} ({fake/total*100:.1f}%)")
        lines.append(f"  Average Score: {avg_score:.3f}")
        
        # Individual results
        lines.append("\n" + "-" * 80)
        lines.append("INDIVIDUAL RESULTS")
        lines.append("-" * 80)
        
        for i, result in enumerate(results, 1):
            status = "✅" if result.authenticity_score >= threshold else "❌" if result.authenticity_score < 0.4 else "⚠️"
            lines.append(f"{i:3}. {status} {result.content_type:8} {result.authenticity_score:.3f} ({result.risk_level})")
        
        return "\n".join(lines)


async def main():
    """Main function."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Setup logging
    log_level = 'DEBUG' if args.verbose else 'WARNING' if args.quiet else 'INFO'
    logger = setup_logger(__name__, level=log_level)
    
    try:
        # Initialize detector
        if not args.quiet:
            print("🔍 Initializing AI Content Authenticity Detector...")
        
        detector = AuthenticityDetector(args.config)
        
        # Process input
        results = []
        
        if args.text:
            # Analyze text
            if not args.quiet:
                print("📝 Analyzing text content...")
            
            result = await detector.analyze_content(
                content=args.text,
                content_type="text",
                detailed=args.detailed,
                use_ensemble=not args.no_ensemble
            )
            results.append(result)
            
        elif args.image:
            # Analyze image
            if not args.quiet:
                print("🖼️ Analyzing image content...")
            
            result = await detector.analyze_content(
                content=args.image,
                content_type="image",
                detailed=args.detailed,
                use_ensemble=not args.no_ensemble
            )
            results.append(result)
            
        elif args.audio:
            # Analyze audio
            if not args.quiet:
                print("🎵 Analyzing audio content...")
            
            result = await detector.analyze_content(
                content=args.audio,
                content_type="audio",
                detailed=args.detailed,
                use_ensemble=not args.no_ensemble
            )
            results.append(result)
            
        elif args.file:
            # Auto-detect file type and analyze
            content_type = determine_content_type(args.file)
            
            if content_type == 'unknown':
                print(f"❌ Error: Unsupported file type: {args.file}", file=sys.stderr)
                sys.exit(1)
            
            if not args.quiet:
                print(f"📄 Analyzing {content_type} file...")
            
            if content_type == 'text':
                # Read text file
                with open(args.file, 'r', encoding='utf-8') as f:
                    content = f.read()
                result = await detector.analyze_content(
                    content=content,
                    content_type="text",
                    detailed=args.detailed,
                    use_ensemble=not args.no_ensemble
                )
            else:
                result = await detector.analyze_content(
                    content=args.file,
                    content_type=content_type,
                    detailed=args.detailed,
                    use_ensemble=not args.no_ensemble
                )
            
            results.append(result)
            
        elif args.batch:
            # Batch analysis
            batch_path = Path(args.batch)
            
            if not batch_path.exists():
                print(f"❌ Error: Directory not found: {args.batch}", file=sys.stderr)
                sys.exit(1)
            
            # Find all supported files
            supported_extensions = {'.txt', '.md', '.jpg', '.jpeg', '.png', '.wav', '.mp3'}
            files = []
            
            for ext in supported_extensions:
                files.extend(batch_path.glob(f'**/*{ext}'))
            
            if not files:
                print(f"❌ Error: No supported files found in: {args.batch}", file=sys.stderr)
                sys.exit(1)
            
            if not args.quiet:
                print(f"📁 Found {len(files)} files for batch analysis...")
            
            # Prepare batch items
            batch_items = []
            for file_path in files:
                content_type = determine_content_type(file_path)
                if content_type != 'unknown':
                    if content_type == 'text':
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                    else:
                        content = str(file_path)
                    
                    batch_items.append({
                        "content": content,
                        "type": content_type,
                        "detailed": args.detailed,
                        "use_ensemble": not args.no_ensemble
                    })
            
            # Run batch analysis
            results = await detector.batch_analyze(batch_items, max_concurrent=3)
        
        # Format and output results
        if len(results) == 1:
            # Single result
            result = results[0]
            
            if args.format == 'json':
                output = json.dumps(format_result_json(result), indent=2)
            else:
                output = format_result_text(result, args.threshold)
        else:
            # Multiple results
            output = format_batch_results(results, args.format, args.threshold)
        
        # Write output
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(output)
            if not args.quiet:
                print(f"📄 Results saved to: {args.output}")
        else:
            print(output)
        
        # Exit with appropriate code
        if len(results) == 1:
            # Single result - exit with 1 if suspicious/fake
            sys.exit(0 if results[0].authenticity_score >= args.threshold else 1)
        else:
            # Batch results - exit with 1 if any suspicious/fake
            suspicious_count = sum(1 for r in results if r.authenticity_score < args.threshold)
            sys.exit(0 if suspicious_count == 0 else 1)
        
    except KeyboardInterrupt:
        print("\n❌ Analysis interrupted by user", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"❌ Error: {str(e)}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
