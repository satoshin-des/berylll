# frozen_string_literal: true

require "bigdecimal" # Ruby 3.4 以降では Gemfile に gem "bigdecimal" が必要
require "matrix"     # Ruby 3.1 以降は bundled gem のため環境により gem "matrix" が必要

RSpec.describe Berylll::Basis do
  # 実装済みメソッド (each) のみで現在のベクトル一覧を取得するヘルパー
  def extract_vectors(basis)
    vectors = []
    basis.each { |vec| vectors << vec }
    vectors
  end

  # 対角成分が 1 の下三角行列 (行列式が常に 1 のため厳密に一次独立かつ全行相異なる)
  def unimodular_basis(dim)
    rows = Array.new(dim) do |i|
      Array.new(dim) do |j|
        if i == j
          1
        elsif j < i
          ((i * 3 + j * 5) % 7) - 3
        else
          0
        end
      end
    end
    Matrix.rows(rows)
  end

  # 対角非ゼロの下三角行列に基本行操作 (行列式不変) を施し、厳密に一次独立な密基底を生成する
  def random_full_rank_basis(rng, rank, dim, bound: 10**40)
    rows = Array.new(rank) do |i|
      Array.new(dim) do |j|
        if j == i
          sign = rng.rand(2).zero? ? 1 : -1
          sign * rng.rand(1..bound)
        elsif j < i || j >= rank
          rng.rand(-bound..bound)
        else
          0
        end
      end
    end

    rank.times do |src|
      dst = rng.rand(0...rank)
      next if src == dst

      coeff = [-3, -2, -1, 1, 2, 3].sample(random: rng)
      dim.times { |c| rows[dst][c] += coeff * rows[src][c] }
    end

    Matrix.rows(rows.shuffle(random: rng))
  end

  describe "#initialize" do
    context "正常系: 多様な次元・数値型" do
      it "正方な整数基底を正しく保持する" do
        raw = Matrix[[1, 0], [0, 1]]
        basis = described_class.new(raw)

        expect(extract_vectors(basis)).to eq([Vector[1, 0], Vector[0, 1]])
      end

      it "1x1 の最小基底を扱える" do
        basis = described_class.new(Matrix[[7]])

        expect(extract_vectors(basis)).to eq([Vector[7]])
      end

      it "非正方 (ランク < 環境次元) の長方基底を扱える" do
        raw = Matrix[
          [1, 0, 2, 0, -1],
          [0, 3, 0, 4, 2]
        ]
        basis = described_class.new(raw)

        expect(extract_vectors(basis)).to eq(raw.row_vectors)
      end

      it "高次元基底 (100x100) を扱える" do
        raw = unimodular_basis(100)
        basis = described_class.new(raw)

        expect(extract_vectors(basis)).to eq(raw.row_vectors)
      end

      it "暗号規模の巨大整数 (Bignum) を劣化なく保持する" do
        big = 2**2048 + 1
        raw = Matrix[[big, -big], [0, big + 1]]
        basis = described_class.new(raw)

        expect(extract_vectors(basis)).to eq(raw.row_vectors)
      end

      it "Rational / Float / BigDecimal などの Numeric を保持する" do
        raw = Matrix[
          [Rational(1, 3), -2, 0.5],
          [BigDecimal("1e100"), Rational(-7, 11), -0.0]
        ]
        basis = described_class.new(raw)

        expect(extract_vectors(basis)).to eq(raw.row_vectors)
      end

      it "freeze された Matrix を受け取っても初期化できる" do
        raw = Matrix[[1, 2], [3, 4]].freeze
        basis = described_class.new(raw)

        expect(extract_vectors(basis)).to eq([Vector[1, 2], Vector[3, 4]])
      end
    end

    context "防御的コピー・カプセル化" do
      it "初期化後に元の Matrix を変更しても影響を受けない" do
        raw = Matrix[[1, 2], [3, 4]]
        basis = described_class.new(raw)

        raw[0, 0] = 999

        expect(extract_vectors(basis)).to eq([Vector[1, 2], Vector[3, 4]])
      end

      it "[] で取得したベクトルを破壊的に変更しても内部状態が壊れない" do
        basis = described_class.new(Matrix[[1, 2], [3, 4]])
        vec = basis[0]
        vec[0] = 999 unless vec.frozen?

        expect(basis[0]).to eq(Vector[1, 2])
      end
    end

    # 以下の異常系はライブラリの設計方針に合わせて期待例外・可否を調整してください
    context "異常系 (設計方針に応じて有効化・例外型を調整)" do
      it "nil を渡すと例外を発生させる" do
        expect { described_class.new(nil) }.to raise_error(StandardError)
      end

      it "空の Matrix (0x0) を拒否する場合" do
        expect { described_class.new(Matrix.empty(0, 0)) }.to raise_error(ArgumentError)
      end

      it "ベクトルの次元が揃っていない (ragged array) 場合に例外を発生させる" do
        # Matrix 自体は生成時に ErrDimensionMismatch を送出するため ragged な Matrix は構築できない
        expect { described_class.new([[1, 2], [3, 4, 5]]) }.to raise_error(StandardError)
      end

      it "要素が空ベクトル Matrix[[]] (1x0) の場合に ArgumentError を発生させる" do
        expect { described_class.new(Matrix[[]]) }.to raise_error(ArgumentError)
      end

      it "Matrix でない配列要素を含む場合に例外を発生させる" do
        expect { described_class.new([1, 2]) }.to raise_error(StandardError)
      end

      it "数値以外 (String / nil / true) を含む場合に例外を発生させる" do
        expect { described_class.new(Matrix[["1", "2"]]) }.to raise_error(TypeError)
        expect { described_class.new(Matrix[[nil, 1]]) }.to raise_error(TypeError)
        expect { described_class.new(Matrix[[true, false]]) }.to raise_error(TypeError)
      end

      it "実格子のみを対象とし Complex を拒否する場合" do
        expect { described_class.new(Matrix[[Complex(1, 2), 0]]) }.to raise_error(TypeError)
      end

      it "ゼロベクトルを拒否する設計の場合" do
        expect { described_class.new(Matrix[[0, 0], [1, 0]]) }.to raise_error(ArgumentError)
      end

      it "線形従属なベクトル集合 (比例・同一参照・本数超過) を拒否する設計の場合" do
        shared = [1, 2]
        expect { described_class.new(Matrix[[1, 2], [2, 4]]) }.to raise_error(ArgumentError)
        expect { described_class.new(Matrix.rows([shared, shared], false)) }.to raise_error(ArgumentError)
        expect { described_class.new(Matrix[[1, 0], [0, 1], [1, 1]]) }.to raise_error(ArgumentError)
      end
    end
  end

  describe "#[]" do
    # 3x3 フルランク (det = 58000)
    subject(:basis) do
      described_class.new(
        Matrix[
          [10, 20, 0],
          [0, 30, 40],
          [50, 0, 60]
        ]
      )
    end

    it "先頭・中間・末尾のインデックスで正しいベクトルを返す" do
      aggregate_failures do
        expect(basis[0]).to eq(Vector[10, 20, 0])
        expect(basis[1]).to eq(Vector[0, 30, 40])
        expect(basis[2]).to eq(Vector[50, 0, 60])
      end
    end

    # Array#[] 互換か IndexError 厳密チェックかで期待値を切り替える
    it "負のインデックスで末尾側から取得できる (Ruby Array 互換の場合)" do
      aggregate_failures do
        expect(basis[-1]).to eq(Vector[50, 0, 60])
        expect(basis[-3]).to eq(Vector[10, 20, 0])
        expect(basis[-4]).to be_nil
      end
    end

    it "範囲外インデックスで nil を返す (raise する設計なら raise_error(IndexError) に変更)" do
      expect(basis[3]).to be_nil
      expect(basis[10**9]).to be_nil
    end

    it "非整数インデックスで TypeError を発生させる" do
      expect { basis["0"] }.to raise_error(TypeError)
      expect { basis[nil] }.to raise_error(TypeError)
    end
  end

  describe "#each" do
    # 3x3 フルランク (det = 13)
    let(:raw) do
      Matrix[
        [1, 2, 0],
        [0, 1, 3],
        [2, 0, 1]
      ]
    end
    subject(:basis) { described_class.new(raw) }

    it "各ベクトルを登録順に yield する" do
      collected = []
      basis.each { |vec| collected << vec }

      expect(collected).to eq(raw.row_vectors)
    end

    it "ブロックなしで呼ぶと Enumerator を返す" do
      enum = basis.each

      expect(enum).to be_an(Enumerator)
      expect(enum.to_a).to eq(raw.row_vectors)
    end

    it "複数回呼び出しても毎回先頭から反復する" do
      expect(extract_vectors(basis)).to eq(raw.row_vectors)
      expect(extract_vectors(basis)).to eq(raw.row_vectors)
    end

    it "break で途中終了できる" do
      collected = []
      basis.each do |vec|
        collected << vec
        break
      end

      expect(collected).to eq([raw.row(0)])
    end

    it "swap や deep_insertion 後の更新された順序で反復する" do
      basis.swap(0, 2)

      expect(extract_vectors(basis)).to eq([raw.row(2), raw.row(1), raw.row(0)])
    end
  end

  describe "#swap" do
    # 4x4 フルランク (det = 188, 各行の二乗ノルムは 5, 10, 21, 62 で相異なる)
    let(:raw) do
      Matrix[
        [1, 0, 0, 2],
        [0, 3, 1, 0],
        [2, 1, 4, 0],
        [-5, 0, 1, 6]
      ]
    end
    subject(:basis) { described_class.new(raw) }

    it "指定した 2 つのベクトルを入れ替える" do
      basis.swap(0, 2)

      expect(extract_vectors(basis)).to eq([raw.row(2), raw.row(1), raw.row(0), raw.row(3)])
    end

    it "隣接要素の入れ替えを正しく行う" do
      basis.swap(1, 2)

      expect(extract_vectors(basis)).to eq([raw.row(0), raw.row(2), raw.row(1), raw.row(3)])
    end

    it "先頭と末尾 (0, n - 1) の入れ替えを正しく行う" do
      basis.swap(0, 3)

      expect(extract_vectors(basis)).to eq([raw.row(3), raw.row(1), raw.row(2), raw.row(0)])
    end

    it "逆順の引数 (j > i) でも同じ結果になる" do
      basis.swap(3, 1)

      expect(extract_vectors(basis)).to eq([raw.row(0), raw.row(3), raw.row(2), raw.row(1)])
    end

    it "同一インデックス swap(i, i) は状態を変えない" do
      basis.swap(2, 2)

      expect(extract_vectors(basis)).to eq(raw.row_vectors)
    end

    it "同じ swap を 2 回適用すると元の基底に戻る (対合性)" do
      basis.swap(1, 3)
      basis.swap(1, 3)

      expect(extract_vectors(basis)).to eq(raw.row_vectors)
    end

    it "1x1 基底で swap(0, 0) が安全に動作する" do
      small = described_class.new(Matrix[[42]])
      small.swap(0, 0)

      expect(extract_vectors(small)).to eq([Vector[42]])
    end

    it "入れ替え後も squared_norm の多重集合が保存される" do
      norms_before = (0...raw.row_count).map { |i| basis.squared_norm(i) }
      basis.swap(0, 3)
      norms_after = (0...raw.row_count).map { |i| basis.squared_norm(i) }

      expect(norms_after).to contain_exactly(*norms_before)
    end

    it "範囲外のインデックスで例外を発生させる (設計方針に応じて調整)" do
      expect { basis.swap(0, 4) }.to raise_error(StandardError)
      expect { basis.swap(-1, 0) }.to raise_error(StandardError)
      expect { basis.swap(4, 5) }.to raise_error(StandardError)
    end
  end

  describe "#deep_insertion" do
    # 5x5 下三角ユニモジュラー基底 (det = 1)
    let(:raw) do
      Matrix[
        [1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [2, 1, 1, 0, 0],
        [3, -1, 2, 1, 0],
        [1, 2, -1, 3, 1]
      ]
    end
    subject(:basis) { described_class.new(raw) }

    it "b_k を位置 i に挿入し b_i..b_{k-1} を 1 つ後ろへずらす" do
      basis.deep_insertion(1, 3)

      expect(extract_vectors(basis)).to eq([raw.row(0), raw.row(3), raw.row(1), raw.row(2), raw.row(4)])
    end

    it "末尾を先頭 (0, n - 1) に挿入する" do
      basis.deep_insertion(0, 4)

      expect(extract_vectors(basis)).to eq([raw.row(4), raw.row(0), raw.row(1), raw.row(2), raw.row(3)])
    end

    it "隣接要素 (k - 1, k) では swap と一致する" do
      b_deep = described_class.new(raw)
      b_swap = described_class.new(raw)

      b_deep.deep_insertion(2, 3)
      b_swap.swap(2, 3)

      expect(extract_vectors(b_deep)).to eq(extract_vectors(b_swap))
    end

    it "任意の 0 <= i < k で隣接 swap 列と完全に一致する" do
      vectors = unimodular_basis(8)

      (0...vectors.row_count).each do |i|
        ((i + 1)...vectors.row_count).each do |k|
          b_deep = described_class.new(vectors)
          b_swaps = described_class.new(vectors)

          b_deep.deep_insertion(i, k)
          (k - 1).downto(i) { |idx| b_swaps.swap(idx, idx + 1) }

          expect(extract_vectors(b_deep)).to eq(extract_vectors(b_swaps)),
            "failed for deep_insertion(#{i}, #{k})"
        end
      end
    end

    it "ベクトル集合とノルムの多重集合を保存する" do
      # 5x5 下三角ユニモジュラー基底 (det = 1, 全行相異なる)
      vectors = Matrix[
        [1, 0, 0, 0, 0],
        [2, 1, 0, 0, 0],
        [3, -1, 1, 0, 0],
        [0, 5, 2, 1, 0],
        [-4, 2, 1, -3, 1]
      ]
      b = described_class.new(vectors)
      norms_before = (0...vectors.row_count).map { |i| b.squared_norm(i) }

      b.deep_insertion(1, 4)

      expect(extract_vectors(b)).to contain_exactly(*vectors.row_vectors)
      norms_after = (0...vectors.row_count).map { |i| b.squared_norm(i) }
      expect(norms_after).to contain_exactly(*norms_before)
    end

    it "100 次元での端から端への挿入 deep_insertion(0, 99) を正しく処理する" do
      vectors = unimodular_basis(100)
      b = described_class.new(vectors)
      b.deep_insertion(0, 99)

      expected = [vectors.row(99)] + vectors.row_vectors[0..98]
      expect(extract_vectors(b)).to eq(expected)
    end

    # 同一・逆順インデックスの扱いは実装仕様に合わせて調整
    it "同一インデックス (i == k) を no-op として扱う (例外設計なら変更)" do
      basis.deep_insertion(2, 2)

      expect(extract_vectors(basis)).to eq(raw.row_vectors)
    end

    it "i > k または範囲外インデックスで例外を発生させる" do
      expect { basis.deep_insertion(3, 1) }.to raise_error(ArgumentError)
      expect { basis.deep_insertion(0, 5) }.to raise_error(StandardError)
      expect { basis.deep_insertion(-1, 2) }.to raise_error(StandardError)
    end
  end

  describe "#inner_product / #squared_norm" do
    context "基本値と幾何学的ケース" do
      it "標準的な整数ベクトルで内積と二乗ノルムを正しく計算する" do
        basis = described_class.new(Matrix[[1, 2], [3, 4]])

        aggregate_failures do
          expect(basis.inner_product(0, 1)).to eq(11)
          expect(basis.squared_norm(0)).to eq(5)
          expect(basis.squared_norm(1)).to eq(25)
        end
      end

      it "直交ベクトルで内積が 0 になる" do
        basis = described_class.new(Matrix[[1, 2, -1], [2, 0, 2]])

        expect(basis.inner_product(0, 1)).to eq(0)
      end

      it "鈍角をなす一次独立ベクトルで負の内積となり狭義のコーシー・シュワルツ不等式が成立する" do
        basis = described_class.new(Matrix[[2, -3, 6], [-4, 5, -11]])

        ip = basis.inner_product(0, 1)
        expect(ip).to eq(-89)
        expect(ip**2).to be < basis.squared_norm(0) * basis.squared_norm(1)
        # 等号は自己内積 (i == j) で成立する
        expect(basis.inner_product(0, 0)**2).to eq(basis.squared_norm(0)**2)
      end

      it "1 次元・負の成分のみのベクトルで正しく計算する" do
        basis = described_class.new(Matrix[[-7]])

        expect(basis.squared_norm(0)).to eq(49)
        expect(basis.inner_product(0, 0)).to eq(49)
      end

      it "非正方・疎ベクトル (1000 次元) で正しく計算する" do
        dim = 1000
        v0 = Array.new(dim, 0)
        v1 = Array.new(dim, 0)
        v0[0] = 3
        v0[-1] = 4
        v1[-1] = -5
        basis = described_class.new(Matrix[v0, v1])

        expect(basis.squared_norm(0)).to eq(25)
        expect(basis.squared_norm(1)).to eq(25)
        expect(basis.inner_product(0, 1)).to eq(-20)
      end

      it "計算の前後で基底の状態を変更しない" do
        raw = Matrix[[1, -2, 3], [4, 5, -6]]
        basis = described_class.new(raw)

        basis.inner_product(0, 1)
        basis.squared_norm(0)
        basis.squared_norm(1)

        expect(extract_vectors(basis)).to eq(raw.row_vectors)
      end
    end

    context "極端な値・精度境界" do
      it "巨大整数 (10**100 規模) で桁落ちなく厳密計算する" do
        big = 10**100
        basis = described_class.new(
          Matrix[
            [big + 1, big],
            [big, big + 1]
          ]
        )

        expected_ip = 2 * big * (big + 1)
        expected_norm = 2 * (big**2) + 2 * big + 1

        expect(basis.inner_product(0, 1)).to eq(expected_ip)
        expect(basis.squared_norm(0)).to eq(expected_norm)
        expect(basis.squared_norm(0) - basis.inner_product(0, 1)).to eq(1)
      end

      it "Rational で循環小数・巨大分母を厳密に計算する" do
        a = Rational(10**50 + 1, 10**50)
        b = Rational(1, 10**50)
        basis = described_class.new(
          Matrix[
            [Rational(1, 3), Rational(1, 3), Rational(1, 3)],
            [a, b, 0]
          ]
        )

        expect(basis.squared_norm(0)).to eq(Rational(1, 3))
        expect(basis.squared_norm(1)).to eq(Rational((10**50 + 1)**2 + 1, 10**100))
      end

      it "BigDecimal で Float の上限を超える値をオーバーフローせず計算する" do
        basis = described_class.new(
          Matrix[
            [BigDecimal("1e200"), BigDecimal("0")],
            [BigDecimal("0.1"), BigDecimal("0.2")]
          ]
        )

        expect(basis.squared_norm(0)).to eq(BigDecimal("1e400"))
        expect(basis.squared_norm(1)).to eq(BigDecimal("0.05"))
      end

      it "Float の -0.0 や Float::EPSILON を破綻せず扱う" do
        # det = -(Float::EPSILON**2) != 0 で一次独立
        basis = described_class.new(
          Matrix[
            [-0.0, Float::EPSILON],
            [Float::EPSILON, -Float::EPSILON]
          ]
        )

        expect(basis.inner_product(0, 1)).to eq(-(Float::EPSILON**2))
        expect(basis.squared_norm(0)).to eq(Float::EPSILON**2)
      end

      it "Float のサブノーマル値 (非正規化数) の二乗アンダーフローを許容する" do
        subnormal = Float::MIN * Float::EPSILON # 約 4.94e-324
        basis = described_class.new(Matrix[[subnormal, 0.0]])

        expect(subnormal).to be > 0.0
        expect(basis.squared_norm(0)).to eq(0.0)
      end

      it "Float のオーバーフロー (1e200) で Infinity になる" do
        basis = described_class.new(Matrix[[1e200, 0.0]])

        expect(basis.squared_norm(0)).to eq(Float::INFINITY)
      end

      it "桁落ち (catastrophic cancellation) が起きる入力での精度を確認する" do
        basis = described_class.new(
          Matrix[
            [1.0, 1e8, 1e8],
            [1.0, 1e8, -1e8]
          ]
        )

        # 数学上の厳密値は 1.0。
        # 単純な左からの Float 加算では (1.0 + 1e16) - 1e16 == 0.0 になる点に注意。
        # 高精度総和 (Kahan / pairwise / Rational 変換等) を実装しているなら eq(1.0) を期待する。
        expect(basis.inner_product(0, 1)).to eq(1.0)
      end
    end

    context "数学的不変条件と固定シードのランダム検証" do
      it "対称性・自己一致・正値性・狭義コーシー・シュワルツ不等式を常に満たす" do
        rng = Random.new(2026)

        20.times do
          rank = rng.rand(1..6)
          dim = rng.rand(rank..10)
          raw = random_full_rank_basis(rng, rank, dim)
          basis = described_class.new(raw)

          (0...rank).each do |i|
            norm_i = basis.squared_norm(i)
            expect(norm_i).to be > 0
            expect(basis.inner_product(i, i)).to eq(norm_i)

            (0...rank).each do |j|
              ip_ij = basis.inner_product(i, j)
              expect(ip_ij).to eq(basis.inner_product(j, i))

              if i == j
                expect(ip_ij**2).to eq(norm_i * basis.squared_norm(j))
              else
                expect(ip_ij**2).to be < norm_i * basis.squared_norm(j)
              end
            end
          end
        end
      end

      it "swap / deep_insertion 後も対応するベクトルの内積が保たれる" do
        # 4x4 フルランク (det = -395)
        basis = described_class.new(
          Matrix[
            [1, 3, -2, 0],
            [4, -1, 5, 1],
            [2, 0, 7, -1],
            [-3, 6, 1, 2]
          ]
        )
        original_ip = basis.inner_product(0, 3)

        basis.deep_insertion(0, 3) # 旧 index 3 -> 新 0, 旧 index 0 -> 新 1
        expect(basis.inner_product(0, 1)).to eq(original_ip)
      end
    end

    context "異常系" do
      subject(:basis) { described_class.new(Matrix[[1, 2], [3, 4]]) }

      it "範囲外または不正なインデックスで例外を発生させる" do
        expect { basis.inner_product(0, 5) }.to raise_error(StandardError)
        expect { basis.squared_norm(5) }.to raise_error(StandardError)
        expect { basis.inner_product("0", 1) }.to raise_error(TypeError)
      end
    end
  end
end
