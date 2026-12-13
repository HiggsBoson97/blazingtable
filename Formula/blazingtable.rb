class Blazingtable < Formula
  desc "Native Apple Silicon (Metal 4 + ANE + Media Engine) RAW renderer with .btgrade sidecars"
  homepage "https://github.com/HiggsBoson97/blazingtable"
  url "https://github.com/HiggsBoson97/blazingtable/archive/refs/tags/v0.7.1.tar.gz"
  sha256 "6f24b93d57725658fcec03dd0f45ee8878544ea95baec3e528f744c40671f7e6"
  license "GPL-3.0-or-later"
  head "https://github.com/HiggsBoson97/blazingtable.git", branch: "main"

  depends_on arch: :arm64
  depends_on :macos
  depends_on "cmake" => :build
  depends_on "ninja" => :build
  depends_on "jpeg-turbo"
  depends_on "libpng"
  depends_on "libraw"
  depends_on "pugixml"

  def install
    ENV["HOMEBREW_PREFIX"] = HOMEBREW_PREFIX.to_s
    system "cmake", "-S", ".", "-B", "build", "-G", "Ninja",
           "-DBLAZINGTABLE_BUILD_BENCH=OFF",
           "-DBLAZINGTABLE_NATIVE_CPU=OFF",
           *std_cmake_args
    system "cmake", "--build", "build"
    system "cmake", "--install", "build"
  end

  def caveats
    <<~EOS
      Blazingtable is a self-contained engine: one binary, one .btgrade sidecar
      format, no catalog database and no shared configuration directory.

      To install the native macOS desktop app into /Applications:
        cp -R #{opt_pkgshare}/Blazingtable.app /Applications/
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/blazingtable-cli --version")
  end
end
