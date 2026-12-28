# frozen_string_literal: true

require 'matrix'

module Berylll
  class GSO
    def initialize(basis)
      unless basis.is_a?(Basis)
        raise TypeError, "expected Basis, got #{basis}"
      end
      
      @basis = basis
      @mu = nil
      @bb = nil
    end

    def compute
      @mu = Matrix.identity(@basis.rank).map(&:to_f)
      @b_star = @basis.get_basis.map(&:to_f)
      @bb = Vector.zero(@basis.rank).map(&:to_f)
      @n = @basis.get_basis.row_count
      @m = @basis.get_basis.column_count

      inv_bb = Vector.zero(@basis.rank).map(&:to_f)

      for i in 0..(@n - 1) do
        v = @basis[i].map(&:to_f)
        norm_sq_old = v.inner_product(v)
        norm_sq_new = norm_sq_old

        if i > 0
          2.times do
            # MGS algorithm
            for j in 0..(i - 1) do
              if inv_bb[j] == 0
                next
              end
              
              delta = v.inner_product(@b_star.row(j)) * inv_bb[j]
              @mu[i, j] += delta

              v -= delta * @b_star.row(j)
            end

            norm_sq_new = v.inner_product(v)
            if norm_sq_new >= 0.5 * norm_sq_old
              break
            end
            norm_sq_old = norm_sq_new
          end
        else
          norm_sq_new = norm_sq_old
        end

        @b_star[i, 0..-1] = v
        @bb[i] = norm_sq_new
        if @bb[i] > 0
          inv_bb[i] = 1.0 / @bb[i]
        else
          inv_bb[i] = 0.0
        end
      end
    end

    def get_bb
      @bb&.dup
    end

    def get_mu
      @mu&.dup
    end
  end
end
