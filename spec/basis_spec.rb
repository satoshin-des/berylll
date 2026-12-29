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

  describe "#axpy" do
    let(:base_matrix) do
      Matrix[
        [1, 2, -1],
        [3, -1, 4],
        [-2, 5, 1]
      ]
    end

    context "正常系: 基本動作・引数順序・境界インデックス" do
      it "正の整数 q で b[i] <- b[i] + q * b[j] を実行し、他の行を変更しない" do
        basis = described_class.new(base_matrix)

        # b[2] <- b[2] + 3 * b[0] = (-2, 5, 1) + 3*(1, 2, -1) = (1, 11, -2)
        basis.axpy(3, 0, 2)

        aggregate_failures do
          expect(basis[0]).to eq(Vector[1, 2, -1])
          expect(basis[1]).to eq(Vector[3, -1, 4])
          expect(basis[2]).to eq(Vector[1, 11, -2])
        end
      end

      it "負の整数 q で減算 (サイズ簡約相当) を正しく実行する" do
        basis = described_class.new(base_matrix)

        # b[1] <- b[1] + (-2) * b[0] = (3, -1, 4) - 2*(1, 2, -1) = (1, -5, 6)
        basis.axpy(-2, 0, 1)

        aggregate_failures do
          expect(basis[0]).to eq(Vector[1, 2, -1])
          expect(basis[1]).to eq(Vector[1, -5, 6])
          expect(basis[2]).to eq(Vector[-2, 5, 1])
        end
      end

      it "i < j (後ろの行を前の行に加算) でも正しく動作する" do
        basis = described_class.new(base_matrix)

        # b[0] <- b[0] + 2 * b[2] = (1, 2, -1) + 2*(-2, 5, 1) = (-3, 12, 1)
        basis.axpy(2, 2, 0)

        aggregate_failures do
          expect(basis[0]).to eq(Vector[-3, 12, 1])
          expect(basis[1]).to eq(Vector[3, -1, 4])
          expect(basis[2]).to eq(Vector[-2, 5, 1])
        end
      end

      it "j と i を逆にした呼び出しで異なる行が更新される (引数順序の検証)" do
        basis_a = described_class.new(Matrix[[1, 0], [0, 1]])
        basis_b = described_class.new(Matrix[[1, 0], [0, 1]])

        basis_a.axpy(5, 0, 1) # b[1] <- b[1] + 5 * b[0] = (5, 1)
        basis_b.axpy(5, 1, 0) # b[0] <- b[0] + 5 * b[1] = (1, 5)

        expect(basis_a[0]).to eq(Vector[1, 0])
        expect(basis_a[1]).to eq(Vector[5, 1])
        expect(basis_b[0]).to eq(Vector[1, 5])
        expect(basis_b[1]).to eq(Vector[0, 1])
      end

      it "q = 0 のときは基底が一切変化しない" do
        basis = described_class.new(base_matrix)

        basis.axpy(0, 0, 2)

        expect(basis[0]).to eq(Vector[1, 2, -1])
        expect(basis[1]).to eq(Vector[3, -1, 4])
        expect(basis[2]).to eq(Vector[-2, 5, 1])
      end

      it "非正方 (ランク < 環境次元, 3x5) の長方基底で正しく動作する" do
        mat = Matrix[
          [1, 0, 2, -1, 3],
          [0, 2, -1, 4, 1],
          [2, -3, 1, 0, -2]
        ]
        basis = described_class.new(mat)

        # b[2] <- b[2] + (-4) * b[1]
        basis.axpy(-4, 1, 2)

        expect(basis[0]).to eq(Vector[1, 0, 2, -1, 3])
        expect(basis[1]).to eq(Vector[0, 2, -1, 4, 1])
        expect(basis[2]).to eq(Vector[2, -11, 5, -16, -6])
      end

      it "Float / Rational 要素を持つ基底でも整数 q で正しく動作する" do
        basis_f = described_class.new(Matrix[[1.5, -0.5], [0.25, 2.0]])
        basis_f.axpy(2, 0, 1)
        expect(basis_f[1][0]).to be_within(1e-12).of(3.25)
        expect(basis_f[1][1]).to be_within(1e-12).of(1.0)

        basis_r = described_class.new(Matrix[[Rational(1, 2), Rational(1, 3)], [Rational(1, 5), Rational(1, 7)]])
        basis_r.axpy(-3, 0, 1)
        expect(basis_r[1]).to eq(Vector[Rational(-13, 10), Rational(-6, 7)])
      end

      it "高次元 (30x30) の基底で対象行のみを正確に更新する" do
        n = 30
        mat = Matrix.identity(n)
        basis = described_class.new(mat)

        basis.axpy(-7, 29, 0)
        basis.axpy(11, 0, 15)

        expected_0 = Array.new(n, 0)
        expected_0[0] = 1
        expected_0[29] = -7

        expected_15 = Array.new(n, 0)
        expected_15[0] = 11
        expected_15[15] = 1
        expected_15[29] = -77

        expect(basis[0]).to eq(Vector.elements(expected_0))
        expect(basis[15]).to eq(Vector.elements(expected_15))
        expect(basis[29]).to eq(mat.row(29))
        expect(basis[1]).to eq(mat.row(1))
      end
    end

    context "数学的不変条件・他メソッドとの整合性・ランダム検証" do
      it "逆操作 axpy(-q, j, i) で元の基底に完全に戻る (可逆性)" do
        basis = described_class.new(base_matrix)

        basis.axpy(7, 1, 2)
        basis.axpy(-7, 1, 2)

        3.times { |r| expect(basis[r]).to eq(base_matrix.row(r)) }
      end

      it "同じ (j, i) への連続適用は q の和の 1 回適用と一致する (加法性)" do
        basis_seq = described_class.new(base_matrix)
        basis_one = described_class.new(base_matrix)

        basis_seq.axpy(4, 0, 2)
        basis_seq.axpy(-9, 0, 2)
        basis_one.axpy(-5, 0, 2)

        3.times { |r| expect(basis_seq[r]).to eq(basis_one[r]) }
      end

      it "更新後の inner_product と squared_norm が数学的等式と一致する" do
        basis = described_class.new(base_matrix)
        q = -3
        j = 0
        i = 2

        norm_i_before = basis.squared_norm(i)
        norm_j_before = basis.squared_norm(j)
        dot_ij_before = basis.inner_product(i, j)
        dot_i1_before = basis.inner_product(i, 1)
        dot_j1_before = basis.inner_product(j, 1)

        basis.axpy(q, j, i)

        # ||b_i + q b_j||^2 = ||b_i||^2 + 2q<b_i, b_j> + q^2 ||b_j||^2
        expected_norm_i = norm_i_before + 2 * q * dot_ij_before + (q**2) * norm_j_before
        # <b_i + q b_j, b_1> = <b_i, b_1> + q<b_j, b_1>
        expected_dot_i1 = dot_i1_before + q * dot_j1_before

        expect(basis.squared_norm(i)).to eq(expected_norm_i)
        expect(basis.inner_product(i, 1)).to eq(expected_dot_i1)
        expect(basis.squared_norm(j)).to eq(norm_j_before)
      end

      it "固定シードのランダム連続 axpy で行列式 (格子体積) が常に保存される" do
        rng = Random.new(2026)
        basis = described_class.new(base_matrix)
        det_initial = base_matrix.determinant

        30.times do
          j = rng.rand(0...3)
          i = (j + rng.rand(1..2)) % 3
          q = rng.rand(-5..5)
          basis.axpy(q, j, i)
        end

        current_matrix = Matrix.rows((0...3).map { |r| basis[r].to_a })
        expect(current_matrix.determinant).to eq(det_initial)
      end

      it "axpy 実行前に [] で取得していたベクトルには影響しない (カプセル化)" do
        basis = described_class.new(base_matrix)
        snapshot = basis[2]

        basis.axpy(5, 0, 2)

        expect(snapshot).to eq(Vector[-2, 5, 1])
        expect(basis[2]).to eq(Vector[3, 15, -4])
      end
    end

    context "異常系・エッジケース (設計方針に応じて調整)" do
      let(:basis) { described_class.new(base_matrix) }

      it "i == j のとき例外を発生させる (格子基底の一次独立性・体積保護)" do
        # 補足: i == j を許可する設計であっても、q = -1 は零ベクトルを生むため禁止が必要です
        expect { basis.axpy(1, 1, 1) }.to raise_error(StandardError)
        expect { basis.axpy(-1, 0, 0) }.to raise_error(StandardError)
      end

      it "1x1 基底では異なる 2 行が存在しないため例外を発生させる" do
        small_basis = described_class.new(Matrix[[5]])
        expect { small_basis.axpy(1, 0, 0) }.to raise_error(StandardError)
      end

      it "範囲外インデックス (負値・n 以上) で例外を発生させる" do
        expect { basis.axpy(1, -1, 0) }.to raise_error(StandardError)
        expect { basis.axpy(1, 0, -1) }.to raise_error(StandardError)
        expect { basis.axpy(1, 3, 0) }.to raise_error(StandardError)
        expect { basis.axpy(1, 0, 3) }.to raise_error(StandardError)
        expect { basis.axpy(1, 10, 0) }.to raise_error(StandardError)
      end

      it "非整数インデックス (String, nil, Float) で例外を発生させる" do
        expect { basis.axpy(1, "0", 1) }.to raise_error(StandardError)
        expect { basis.axpy(1, 0, "1") }.to raise_error(StandardError)
        expect { basis.axpy(1, nil, 1) }.to raise_error(StandardError)
        expect { basis.axpy(1, 0, nil) }.to raise_error(StandardError)
        expect { basis.axpy(1, 0.5, 1) }.to raise_error(StandardError)
        expect { basis.axpy(1, 0, 1.5) }.to raise_error(StandardError)
      end

      it "数値以外の q (String, nil) で例外を発生させる" do
        expect { basis.axpy("2", 0, 1) }.to raise_error(StandardError)
        expect { basis.axpy(nil, 0, 1) }.to raise_error(StandardError)
      end

      it "非整数の q (Float, Rational) を禁止する設計の場合に例外を発生させる" do
        # 補足: q に任意の Numeric (Float / Rational) を許可する設計なら、
        # このテストを削除して正常系 (例: axpy(0.5, 0, 1)) に置き換えてください
        expect { basis.axpy(0.5, 0, 1) }.to raise_error(StandardError)
        expect { basis.axpy(Rational(1, 2), 0, 1) }.to raise_error(StandardError)
      end
    end
  end
end
