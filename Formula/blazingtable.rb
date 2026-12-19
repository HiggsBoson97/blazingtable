class Blazingtable < Formula
  desc "Native Apple Silicon (Metal 4 + CoreML + Media Engine) RAW studio with .btgrade sidecars"
  homepage "https://github.com/HiggsBoson97/blazingtable"
  # The pinned v0.9.6 tag archive for this release; the digest is the one the
  # release workflow's checksum step publishes for the tag tarball, so a Homebrew
  # install fetches exactly the shipped source.
  url "https://github.com/HiggsBoson97/blazingtable/archive/refs/tags/v0.9.6.tar.gz"
  sha256 "9369c15a1357a77710c9df7514d2e4418d756a0e903ddcfe0bbf39cc8cad83bb"
  license "GPL-3.0-or-later"
  head "https://github.com/HiggsBoson97/blazingtable.git", branch: "main"

  depends_on arch: :arm64
  depends_on :macos
  depends_on "cmake" => :build
  depends_on "ninja" => :build
  depends_on "jpeg-turbo"

  def install
    ENV["HOMEBREW_PREFIX"] = HOMEBREW_PREFIX.to_s
    system "cmake", "-S", ".", "-B", "build", "-G", "Ninja",
           "-DBLAZINGTABLE_NATIVE_CPU=OFF",
           *std_cmake_args
    system "cmake", "--build", "build"
    system "cmake", "--install", "build"
  end

  def caveats
    <<~EOS
      Blazingtable is a self-contained engine: one binary, one .btgrade sidecar
      format, no catalog database and no shared configuration directory.

      AI ops (ai_mask, ai_denoise, ai_raw_denoise, ai_upscale) need the canonical
      CoreML weights installed and SHA-256 verified:
        blazingtable models install
      Missing weights fail loudly with [MODEL_NOT_INSTALLED] (exit 4).

      To install the native macOS desktop app into /Applications:
        cp -R #{opt_pkgshare}/Blazingtable.app /Applications/
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/blazingtable", "--version")
    assert_match "blazingtable", shell_output("#{bin}/blazingtable", "version")
  end
end
