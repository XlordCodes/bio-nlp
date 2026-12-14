import React from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";

/**
 * ErrorBoundary
 * --------------
 * Catches JavaScript errors anywhere in its child component tree, logs them,
 * and renders a localized fallback UI instead of crashing/unmounting the entire app.
 */
export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error("ErrorBoundary caught an error in visualization component:", error, errorInfo);
  }

  handleReset = () => {
    this.setState({ hasError: false, error: null });
  };

  render() {
    if (this.state.hasError) {
      if (this.props.fallback) {
        return this.props.fallback;
      }
      return (
        <div className="rounded-lg border border-destructive/40 bg-destructive/10 p-6 shadow-panel">
          <div className="flex items-start gap-3 text-destructive">
            <AlertTriangle className="h-5 w-5 shrink-0 mt-0.5" aria-hidden="true" />
            <div className="space-y-1">
              <h3 className="font-mono text-sm font-semibold">
                {this.props.title || "Visualization failed to render"}
              </h3>
              <p className="text-xs text-ink-muted">
                {this.state.error?.message || "An unexpected error occurred while rendering the output."}
              </p>
              <button
                onClick={this.handleReset}
                className="mt-3 inline-flex items-center gap-1.5 rounded bg-destructive/20 px-2.5 py-1 font-mono text-xs text-destructive hover:bg-destructive/30 transition-colors cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Retry
              </button>
            </div>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
