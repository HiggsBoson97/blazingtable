class Blazingtable < Formula
  desc "Native Apple Silicon (Metal 4 + ANE + Media Engine) RAW processor for darktable .xmp"
  homepage "https://github.com/HiggsBoson97/blazingtable"
  url "https://github.com/HiggsBoson97/blazingtable/archive/refs/tags/v0.3.0.tar.gz"
  sha256 "8524aadd9e2cadee8218e5abd60c93e2687eca75d86790703dcef04895f4dbd1"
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
      Blazingtable installs completely side-by-side with stock darktable.app
      (zero shared config, cache, or SQLite files).

      To install the native macOS desktop app into /Applications:
        cp -R #{opt_pkgshare}/Blazingtable.app /Applications/
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/blazingtable-cli --version")
  end
end
