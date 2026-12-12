"use client";

import React from "react";
import { User, Lock, ArrowRight } from "lucide-react";

// --- HELPER COMPONENTS (ICONS) ---

const GoogleIcon = () => (
  <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" viewBox="0 0 48 48">
    <path
      fill="#FFC107"
      d="M43.611 20.083H42V20H24v8h11.303c-1.649 4.657-6.08 8-11.303 8-6.627 0-12-5.373-12-12s5.373-12 12-12c3.059 0 5.842 1.154 7.961 3.039l5.657-5.657C34.046 6.053 29.268 4 24 4 12.955 4 4 12.955 4 24s8.955 20 20 20 20-8.955 20-20c0-2.641-.21-5.236-.611-7.743z"
    />
    <path
      fill="#FF3D00"
      d="M6.306 14.691l6.571 4.819C14.655 15.108 18.961 12 24 12c3.059 0 5.842 1.154 7.961 3.039l5.657-5.657C34.046 6.053 29.268 4 24 4 16.318 4 9.656 8.337 6.306 14.691z"
    />
    <path
      fill="#4CAF50"
      d="M24 44c5.166 0 9.86-1.977 13.409-5.192l-6.19-5.238C29.211 35.091 26.715 36 24 36c-5.202 0-9.619-3.317-11.283-7.946l-6.522 5.025C9.505 39.556 16.227 44 24 44z"
    />
    <path
      fill="#1976D2"
      d="M43.611 20.083H42V20H24v8h11.303c-.792 2.237-2.231 4.166-4.087 5.571l6.19 5.238C42.022 35.026 44 30.038 44 24c0-2.641-.21-5.236-.611-7.743z"
    />
  </svg>
);

// --- TYPE DEFINITIONS ---

export interface SignInPageProps {
  title?: string;
  subtitle?: string;
  /** Looping background video (muted, no audio). */
  videoSrc?: string;
  /** Still image shown while the video loads, and for reduced-motion users. */
  posterSrc?: string;
  onSignIn?: (event: React.FormEvent<HTMLFormElement>) => void;
  onGoogleSignIn?: () => void;
  onForgotPassword?: () => void;
  onSignUp?: () => void;
}

// --- SUB-COMPONENTS ---

const UnderlineInput = ({
  icon,
  ...props
}: React.InputHTMLAttributes<HTMLInputElement> & { icon: React.ReactNode }) => (
  <div className="flex items-center gap-3 border-b-2 border-white/70 pb-2 text-white/80 transition-colors focus-within:border-white">
    <span className="shrink-0">{icon}</span>
    <input
      {...props}
      className="w-full bg-transparent text-sm text-white placeholder:text-white/70 focus:outline-none"
    />
  </div>
);

// --- MAIN COMPONENT ---

export const SignInPage: React.FC<SignInPageProps> = ({
  title = "Welcome Back",
  subtitle = "Sign in to continue",
  videoSrc,
  posterSrc,
  onSignIn,
  onGoogleSignIn,
  onForgotPassword,
  onSignUp,
}) => {
  return (
    <div className="relative flex min-h-[100dvh] w-full items-center justify-center overflow-hidden bg-black p-4 font-ubuntu">
      {/* Background layer 1: still poster (fallback / reduced motion) */}
      {posterSrc && (
        <div
          className="absolute inset-0 bg-cover bg-center"
          style={{ backgroundImage: `url(${posterSrc})` }}
        />
      )}

      {/* Background layer 2: animated fluid video */}
      {videoSrc && (
        <video
          className="bg-video absolute inset-0 h-full w-full object-cover"
          src={videoSrc}
          poster={posterSrc}
          autoPlay
          muted
          loop
          playsInline
          preload="auto"
          aria-hidden="true"
        />
      )}

      {/* Light overlay for contrast */}
      <div className="absolute inset-0 bg-black/10" />

      {/* Glass card: blurs the moving background behind it */}
      <div className="animate-card relative w-full max-w-sm rounded-3xl border border-white/25 bg-white/[0.07] p-8 shadow-2xl shadow-black/40 backdrop-blur-2xl backdrop-saturate-150">
        <div className="text-center">
          <h1 className="text-3xl font-bold text-white">{title}</h1>
          <p className="mt-2 text-sm text-white/70">{subtitle}</p>
        </div>

        <form className="mt-10 space-y-8" onSubmit={onSignIn}>
          <UnderlineInput
            name="email"
            type="email"
            placeholder="Email Address"
            autoComplete="email"
            icon={<User className="h-4 w-4" />}
          />

          <UnderlineInput
            name="password"
            type="password"
            placeholder="Password"
            autoComplete="current-password"
            icon={<Lock className="h-4 w-4" />}
          />

          <div>
            <button
              type="button"
              onClick={onForgotPassword}
              className="text-xs text-white/70 transition-colors hover:text-white hover:underline"
            >
              Forgot Password?
            </button>
          </div>

          <button
            type="submit"
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#1f5bff] py-3 text-sm font-medium text-white shadow-lg shadow-blue-900/40 transition-colors hover:bg-[#3d71ff]"
          >
            Sign In <ArrowRight className="h-4 w-4" />
          </button>
        </form>

        {/* Divider */}
        <div className="my-8 flex items-center gap-4">
          <span className="h-px flex-1 bg-white/25" />
          <span className="text-[11px] uppercase tracking-wider text-white/60">
            Or continue with
          </span>
          <span className="h-px flex-1 bg-white/25" />
        </div>

        <button
          type="button"
          onClick={onGoogleSignIn}
          className="flex w-full items-center justify-center gap-3 rounded-xl bg-white/90 py-3 text-sm font-medium text-slate-700 transition-colors hover:bg-white"
        >
          <GoogleIcon />
          Sign in with Google
        </button>

        <p className="mt-6 text-center text-xs text-white/50">
          Don&apos;t have an account?{" "}
          <button
            type="button"
            onClick={onSignUp}
            className="font-bold text-sky-400 transition-colors hover:text-sky-300"
          >
            Sign Up
          </button>
        </p>
      </div>
    </div>
  );
};
