import { Component, type ErrorInfo, type ReactNode } from 'react';

/**
 * Keeps one broken page from blanking the whole site.
 *
 * Without it, any error while rendering unmounts the entire React tree and the
 * window goes black -- which is what happened on 2026-12-22 when the Discover
 * page read a field (`leaders`) that a not-yet-restarted API did not send. The
 * header and the other tabs had nothing to do with it and went with it.
 *
 * Wrapped around each tab's content with `key` set to the tab, so switching tabs
 * gives a fresh boundary and the error does not follow the reader around.
 */
export default class ErrorBoundary extends Component<
  { children: ReactNode; label: string },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(`${this.props.label} failed to render`, error, info.componentStack);
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div
        className="rounded-xl p-5 text-sm"
        style={{ background: 'var(--card)', border: '1px solid #f4433666', color: 'var(--muted-foreground)' }}
      >
        <div className="font-display font-bold mb-1" style={{ color: '#f44336' }}>
          {this.props.label} could not be shown
        </div>
        <div className="mb-3">
          Something on this page failed to render. The other tabs still work. If the API was
          just updated, restarting it usually fixes this.
        </div>
        <code className="text-xs" style={{ color: 'var(--foreground)' }}>
          {error.message}
        </code>
        <div className="mt-3">
          <button
            type="button"
            onClick={() => this.setState({ error: null })}
            className="text-xs px-3 py-1 rounded-lg"
            style={{ background: 'var(--secondary)', color: 'var(--foreground)', border: '1px solid var(--border)' }}
          >
            Try again
          </button>
        </div>
      </div>
    );
  }
}
